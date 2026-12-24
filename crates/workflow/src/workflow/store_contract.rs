//! The contract every workflow store keeps, which the stores' tests run. The database store's test
//! needs an application, so it lives in the `laravel-rust` package and reaches the contract
//! through the `testing` feature.

use std::collections::BTreeMap;
use std::time::Duration;

use jiff::Timestamp;

use super::store::{PURGED_INPUT, *};
use super::{ErasedStore, RunId, Status};

fn new_run(id: RunId, now: Timestamp) -> NewRun {
    NewRun {
        id,
        workflow: "orders.checkout".into(),
        input: "{\"order_id\":1}".into(),
        context: "{}".into(),
        connection: "sync".into(),
        queue: "default".into(),
        created_at: now,
        wake_at: now,
        attributes: BTreeMap::from([("tenant".into(), "acme".into())]),
        unique: None,
        purge: false,
        tokens: Vec::new(),
    }
}

/// What every store must do: hand a run's lease to one claimer at a time, let one unfinished run
/// own a token, give a resume to the token's owner and nothing to a token without one, and number
/// a run's values in order.
pub async fn contract(store: &dyn ErasedStore) {
    let now = Timestamp::from_second(1_800_000_000).unwrap();
    let id = RunId::generate();
    assert_eq!(store.create(new_run(id, now)).await.unwrap(), Created::Saved);

    let Claim::Claimed { run, entries, lease } = store.claim(id, Duration::from_secs(60)).await.unwrap() else {
        panic!("the first claim takes the lease");
    };
    assert_eq!(
        (run.status, run.input.as_str(), entries.len()),
        (Status::Running, "{\"order_id\":1}", 0)
    );
    assert_eq!(store.claim(id, Duration::from_secs(60)).await.unwrap(), Claim::Held);
    assert_eq!(run.attributes["tenant"], "acme");

    let entry = Entry {
        kind: Kind::Step,
        name: "charge card".into(),
        status: EntryStatus::Pending,
        tries: 1,
        output: None,
        error: Some("declined".into()),
        wake_at: Some(now),
        started_at: now,
        finished_at: None,
    };
    assert!(store.record(id, &lease, entry.clone()).await.unwrap());
    let completed = Entry {
        status: EntryStatus::Completed,
        tries: 2,
        output: Some("\"re_1\"".into()),
        error: None,
        finished_at: Some(now),
        ..entry
    };
    assert!(store.record(id, &lease, completed.clone()).await.unwrap());
    assert_eq!(
        store.entries(id).await.unwrap(),
        [completed],
        "an entry replaces its namesake"
    );

    // A resume for a token that no run owns keeps nothing, and a wait claims the token...
    assert_eq!(store.resume("late", "1".into()).await.unwrap(), Delivery::NotFound);
    assert_eq!(store.wait(id, &lease, "late", 1).await.unwrap(), Waited::Waiting);
    assert_eq!(store.waiting("late").await.unwrap(), Some(id));
    assert_eq!(store.resume("late", "2".into()).await.unwrap(), Delivery::Due(id));
    assert_eq!(
        store.wait(id, &lease, "late", 1).await.unwrap(),
        Waited::Value("2".into())
    );
    assert_eq!(
        store.waiting("late").await.unwrap(),
        None,
        "a run that took its value doesn't wait"
    );

    // The run still owns the token, so a value that arrives while it doesn't wait queues on it...
    assert_eq!(store.resume("late", "3".into()).await.unwrap(), Delivery::Queued(id));
    assert_eq!(
        store.wait(id, &lease, "late", 2).await.unwrap(),
        Waited::Value("3".into())
    );
    assert_eq!(store.wait(id, &lease, "late", 3).await.unwrap(), Waited::Waiting);
    assert_eq!(store.resume("late", "4".into()).await.unwrap(), Delivery::Due(id));
    assert_eq!(store.wait(id, &lease, "timeout", 1).await.unwrap(), Waited::Waiting);
    assert!(store.stop_waiting(id, &lease, "timeout").await.unwrap());
    assert_eq!(store.resume("timeout", "5".into()).await.unwrap(), Delivery::Queued(id));

    assert!(
        store
            .release(id, &lease, Outcome::Waiting { wake_at: None }, now)
            .await
            .unwrap()
    );
    assert!(
        !store
            .release(id, &lease, Outcome::Waiting { wake_at: None }, now)
            .await
            .unwrap()
    );
    let overdue: Vec<RunId> = store.overdue(now).await.unwrap().iter().map(|run| run.id).collect();
    assert_eq!(overdue, [id], "a value the run waits for and hasn't read is due");

    // Reading the value ends the wait, so the run is no longer due...
    let Claim::Claimed { lease, .. } = store.claim(id, Duration::ZERO).await.unwrap() else {
        panic!("the second claim takes the lease");
    };
    assert_eq!(
        store.wait(id, &lease, "late", 3).await.unwrap(),
        Waited::Value("4".into())
    );
    assert!(
        store
            .release(id, &lease, Outcome::Waiting { wake_at: None }, now)
            .await
            .unwrap()
    );
    assert!(store.overdue(now).await.unwrap().is_empty(), "taken values aren't due");
    let Claim::Claimed { lease, .. } = store.claim(id, Duration::ZERO).await.unwrap() else {
        panic!("the third claim takes the lease");
    };
    let labels = BTreeMap::from([("tenant".into(), "acme".into()), ("phase".into(), "billing".into())]);
    assert!(store.set_attributes(id, &lease, labels).await.unwrap());
    let failed = Outcome::Failed {
        error: "the step `charge card` failed".into(),
    };
    assert!(store.release(id, &lease, failed, now).await.unwrap());
    assert_eq!(store.claim(id, Duration::from_secs(60)).await.unwrap(), Claim::Ended);
    assert_eq!(
        store.resume("late", "6".into()).await.unwrap(),
        Delivery::NotFound,
        "a failed run gives up its tokens"
    );

    let mut filter = Filter {
        status: Some(Status::Failed),
        workflow: None,
        attributes: BTreeMap::from([("phase".into(), "billing".into())]),
        limit: 10,
    };
    let listed = store.list(filter.clone()).await.unwrap();
    assert_eq!(listed.iter().map(|run| run.id).collect::<Vec<_>>(), [id]);
    assert_eq!(listed[0].attributes.len(), 2);
    filter.attributes.insert("tenant".into(), "other".into());
    assert!(
        store.list(filter).await.unwrap().is_empty(),
        "every attribute must match"
    );
    assert!(store.retry(id, now).await.unwrap());
    assert_eq!(store.find(id).await.unwrap().unwrap().status, Status::Pending);
    assert_eq!(store.overdue(now).await.unwrap().len(), 1);
    let Claim::Claimed { lease, .. } = store.claim(id, Duration::from_secs(60)).await.unwrap() else {
        panic!("a retried run can be claimed again");
    };
    assert_eq!(
        store.wait(id, &lease, "late", 1).await.unwrap(),
        Waited::Value("2".into()),
        "a retried run claims its token again and reads its values again"
    );
    assert!(store.cancel(id, Some("closed".into()), now).await.unwrap());
    assert!(!store.cancel(id, None, now).await.unwrap());
    assert!(
        !store.renew(id, &lease, Duration::from_secs(60)).await.unwrap(),
        "cancelling revokes the held lease"
    );
    let cancelled = store.find(id).await.unwrap().unwrap();
    assert_eq!(
        (cancelled.status, cancelled.error.as_deref()),
        (Status::Cancelled, Some("closed"))
    );
    assert_eq!(
        store.resume("late", "7".into()).await.unwrap(),
        Delivery::NotFound,
        "a cancelled run gives up its tokens"
    );
    assert_eq!(
        store.prune(now).await.unwrap(),
        0,
        "a run that finished at `now` isn't before it"
    );
    assert_eq!(store.prune(now + jiff::SignedDuration::from_secs(1)).await.unwrap(), 1);
    assert_eq!(store.find(id).await.unwrap(), None);

    // One unfinished run owns a token at a time, from its start when it claims the token there...
    let token = "expenses.5.decision";
    let (owner, rival, later) = (RunId::generate(), RunId::generate(), RunId::generate());
    let claiming = |id| NewRun {
        tokens: vec![token.into()],
        ..new_run(id, now)
    };
    assert_eq!(store.create(claiming(owner)).await.unwrap(), Created::Saved);
    assert_eq!(
        store.resume(token, "\"early\"".into()).await.unwrap(),
        Delivery::Queued(owner),
        "a run that claims a token at its start keeps the values sent before it waits"
    );
    assert_eq!(
        store.create(claiming(rival)).await.unwrap(),
        Created::Taken {
            token: token.into(),
            owner
        }
    );
    assert_eq!(store.find(rival).await.unwrap(), None);
    assert_eq!(store.create(new_run(later, now)).await.unwrap(), Created::Saved);
    let Claim::Claimed { lease: later_lease, .. } = store.claim(later, Duration::from_secs(60)).await.unwrap() else {
        panic!("the later run takes its lease");
    };
    assert_eq!(
        store.wait(later, &later_lease, token, 1).await.unwrap(),
        Waited::Taken(owner)
    );
    let Claim::Claimed { lease: owner_lease, .. } = store.claim(owner, Duration::ZERO).await.unwrap() else {
        panic!("the owner takes its lease");
    };
    assert_eq!(
        store.wait(owner, &owner_lease, token, 1).await.unwrap(),
        Waited::Value("\"early\"".into())
    );
    let completed = Outcome::Completed { output: "null".into() };
    assert!(store.release(owner, &owner_lease, completed, now).await.unwrap());

    // ...and a finished run gives the token up, so a stale value reaches no later run...
    assert_eq!(
        store.resume(token, "\"stale\"".into()).await.unwrap(),
        Delivery::NotFound
    );
    assert_eq!(
        store.wait(later, &later_lease, token, 1).await.unwrap(),
        Waited::Waiting,
        "a later run claims the token and reads none of the old values"
    );
    assert_eq!(store.waiting(token).await.unwrap(), Some(later));
    assert!(store.cancel(later, None, now).await.unwrap());

    // An unfinished run holds its unique key, and a finished one gives it up...
    let (first, second, third) = (RunId::generate(), RunId::generate(), RunId::generate());
    let unique = |id| NewRun {
        unique: Some("orders.42".into()),
        ..new_run(id, now)
    };
    assert_eq!(store.create(unique(first)).await.unwrap(), Created::Saved);
    assert_eq!(store.create(unique(second)).await.unwrap(), Created::Existing(first));
    assert_eq!(store.find(second).await.unwrap(), None);
    assert!(store.cancel(first, None, now).await.unwrap());
    assert_eq!(store.create(unique(third)).await.unwrap(), Created::Saved);

    // A retried run holds its unique key again, so a duplicate start joins
    // the retried run instead of starting alongside it...
    let (revived, duplicate) = (RunId::generate(), RunId::generate());
    let unique_run = |id| NewRun {
        unique: Some("orders.99".into()),
        ..new_run(id, now)
    };
    assert_eq!(store.create(unique_run(revived)).await.unwrap(), Created::Saved);
    let Claim::Claimed {
        lease: revived_lease, ..
    } = store.claim(revived, Duration::ZERO).await.unwrap()
    else {
        panic!("the unique run takes its lease");
    };
    assert!(
        store
            .release(revived, &revived_lease, Outcome::Failed { error: "boom".into() }, now)
            .await
            .unwrap()
    );
    assert!(store.retry(revived, now).await.unwrap());
    assert_eq!(
        store.create(unique_run(duplicate)).await.unwrap(),
        Created::Existing(revived)
    );
    assert_eq!(store.find(duplicate).await.unwrap(), None);
    assert!(store.cancel(revived, None, now).await.unwrap());

    // A purged run loses its data when it finishes, and can't be retried...
    let purged = RunId::generate();
    let run = NewRun {
        purge: true,
        ..new_run(purged, now)
    };
    store.create(run).await.unwrap();
    let Claim::Claimed {
        lease: purged_lease, ..
    } = store.claim(purged, Duration::ZERO).await.unwrap()
    else {
        panic!("the purged run takes its lease");
    };
    let step = Entry {
        kind: Kind::Step,
        name: "read bank details".into(),
        status: EntryStatus::Completed,
        tries: 1,
        output: Some("\"DE89\"".into()),
        error: None,
        wake_at: None,
        started_at: now,
        finished_at: Some(now),
    };
    assert!(store.record(purged, &purged_lease, step).await.unwrap());
    let failed = Outcome::Failed { error: "secret".into() };
    assert!(store.release(purged, &purged_lease, failed, now).await.unwrap());
    let record = store.find(purged).await.unwrap().unwrap();
    assert_eq!(
        (
            record.status,
            record.input.as_str(),
            record.error,
            record.attributes.len()
        ),
        (Status::Failed, PURGED_INPUT, None, 1)
    );
    let entries = store.entries(purged).await.unwrap();
    assert_eq!(
        (entries[0].name.as_str(), entries[0].output.as_deref()),
        ("read bank details", None)
    );
    assert!(!store.retry(purged, now).await.unwrap());

    // A stale lease whose claim expired and was taken over can't write, renew, or release...
    let fenced = RunId::generate();
    assert_eq!(store.create(new_run(fenced, now)).await.unwrap(), Created::Saved);
    let Claim::Claimed { lease: stale, .. } = store.claim(fenced, Duration::ZERO).await.unwrap() else {
        panic!("the first worker takes the lease");
    };
    let Claim::Claimed { lease: current, .. } = store.claim(fenced, Duration::from_secs(60)).await.unwrap() else {
        panic!("a second worker reclaims an expired lease");
    };
    assert_ne!(stale, current, "each claim must issue a distinct lease token");

    let current_step = Entry {
        kind: Kind::Step,
        name: "charge".into(),
        status: EntryStatus::Completed,
        tries: 1,
        output: Some("\"current\"".into()),
        error: None,
        wake_at: None,
        started_at: now,
        finished_at: Some(now),
    };
    let stale_step = Entry {
        output: Some("\"stale\"".into()),
        ..current_step.clone()
    };
    assert!(store.record(fenced, &current, current_step.clone()).await.unwrap());
    assert!(
        store
            .set_attributes(fenced, &current, BTreeMap::from([("owner".into(), "current".into())]))
            .await
            .unwrap()
    );
    assert_eq!(
        store.wait(fenced, &current, "fenced.active", 1).await.unwrap(),
        Waited::Waiting
    );

    assert!(!store.record(fenced, &stale, stale_step).await.unwrap());
    assert_eq!(store.entries(fenced).await.unwrap(), [current_step]);
    assert_eq!(
        store.wait(fenced, &stale, "fenced.stale", 1).await.unwrap(),
        Waited::Lost
    );
    assert_eq!(store.waiting("fenced.stale").await.unwrap(), None);
    assert!(!store.stop_waiting(fenced, &stale, "fenced.active").await.unwrap());
    assert_eq!(store.waiting("fenced.active").await.unwrap(), Some(fenced));
    assert!(
        !store
            .set_attributes(fenced, &stale, BTreeMap::from([("owner".into(), "stale".into())]))
            .await
            .unwrap()
    );
    assert_eq!(
        store.find(fenced).await.unwrap().unwrap().attributes["owner"],
        "current"
    );
    assert!(!store.renew(fenced, &stale, Duration::from_secs(60)).await.unwrap());
    assert!(
        !store
            .release(
                fenced,
                &stale,
                Outcome::Completed {
                    output: "\"stale\"".into()
                },
                now,
            )
            .await
            .unwrap()
    );
    assert!(
        !store
            .release(fenced, &stale, Outcome::Waiting { wake_at: None }, now)
            .await
            .unwrap()
    );
    assert_eq!(store.find(fenced).await.unwrap().unwrap().status, Status::Running);

    assert!(store.renew(fenced, &current, Duration::from_secs(60)).await.unwrap());
    assert!(
        store
            .release(
                fenced,
                &current,
                Outcome::Completed {
                    output: "\"current\"".into()
                },
                now,
            )
            .await
            .unwrap()
    );
    let finished = store.find(fenced).await.unwrap().unwrap();
    assert_eq!(
        (finished.status, finished.output.as_deref()),
        (Status::Completed, Some("\"current\""))
    );
    assert!(!store.renew(fenced, &current, Duration::from_secs(60)).await.unwrap());
    assert!(!store.stop_waiting(fenced, &current, "fenced.active").await.unwrap());
    assert_eq!(
        store.wait(fenced, &current, "fenced.after", 1).await.unwrap(),
        Waited::Lost
    );
    assert!(!store.set_attributes(fenced, &current, BTreeMap::new()).await.unwrap());
}
