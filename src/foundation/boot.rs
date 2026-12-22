use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use futures_util::FutureExt;
use futures_util::future::{BoxFuture, Shared};

use super::provider::Providers;
use crate::cache::{CacheManager, CacheManagerInternals as _};
use crate::container::Container;
use crate::context::{self, Context, Internals};
use crate::error::{Error, ErrorInternals as _, Result};
use crate::errors::panic;

pub type Booted = Box<dyn FnOnce(Container) -> BoxFuture<'static, Result<()>> + Send>;

type SharedBoot = Shared<BoxFuture<'static, Result<()>>>;

pub struct Boot {
    /// Set to `true` once boot succeeds so hot paths skip cloning and polling `Shared`.
    ready: Arc<AtomicBool>,
    /// The current boot attempt, shared by every caller waiting on it. `Boot`
    /// keeps the future instead of the first caller owning it, so a caller
    /// that stops waiting, such as on a timeout, doesn't cancel the boot.
    /// The next caller resumes it. A *failed* attempt is dropped once it
    /// completes, so the next caller starts a fresh attempt instead of
    /// replaying the stored error forever; the fresh attempt resumes from
    /// the progress the failed one made (see `Attempt`).
    current: Mutex<Option<(u64, SharedBoot)>>,
    next_generation: std::sync::atomic::AtomicU64,
    attempt: Arc<Attempt>,
}

/// Everything a boot attempt needs, plus the progress made so far.
///
/// Provider `boot` hooks and the final cache check can simply be run
/// again, so a retry re-runs only the providers that have not succeeded
/// yet. `booted` callbacks are `FnOnce`: each one is taken out of its slot
/// when it runs, so a retry never runs one twice. A callback that fails
/// is gone for good, so its error is kept in `booted_failure` and replayed
/// on later attempts rather than letting the boot succeed without it.
struct Attempt {
    app: Weak<context::App>,
    providers: Providers,
    booted: Mutex<Vec<Option<Booted>>>,
    next_provider: Mutex<usize>,
    booted_failure: Mutex<Option<Error>>,
    ready: Arc<AtomicBool>,
}

impl Boot {
    pub(crate) fn new(app: Weak<context::App>, providers: Providers, booted: Vec<Booted>) -> Self {
        let ready = Arc::new(AtomicBool::new(false));
        Self {
            current: Mutex::new(None),
            next_generation: std::sync::atomic::AtomicU64::new(0),
            attempt: Arc::new(Attempt {
                app,
                providers,
                booted: Mutex::new(booted.into_iter().map(Some).collect()),
                next_provider: Mutex::new(0),
                booted_failure: Mutex::new(None),
                ready: Arc::clone(&ready),
            }),
            ready,
        }
    }

    pub(crate) fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    pub(crate) async fn run(&self) -> Result<()> {
        if self.is_ready() {
            return Ok(());
        }
        let (generation, attempt) = {
            let mut current = self.current.lock().unwrap();
            let entry = current.get_or_insert_with(|| {
                let generation = self.next_generation.fetch_add(1, Ordering::SeqCst);
                let attempt = Arc::clone(&self.attempt);
                let ready = Arc::clone(&attempt.ready);
                let shared = panic::catch(async move { boot(attempt).await }.map(Ok))
                    .map(move |caught| {
                        let result =
                            caught.unwrap_or_else(|error| Err(error.for_boot("booting the application failed")));
                        if result.is_ok() {
                            ready.store(true, Ordering::Release);
                        }
                        result
                    })
                    .boxed()
                    .shared();
                (generation, shared)
            });
            (entry.0, entry.1.clone())
        };
        let result = attempt.await;
        if result.is_err() {
            // Drop the failed attempt so the next caller retries instead of
            // being handed this same error for the rest of the process. Only
            // clear the slot if it still holds *this* attempt: another waiter
            // may already have dropped it and a newer attempt may be running.
            let mut current = self.current.lock().unwrap();
            if current.as_ref().is_some_and(|(stored, _)| *stored == generation) {
                *current = None;
            }
        }
        result
    }
}

async fn boot(attempt: Arc<Attempt>) -> Result<()> {
    if let Some(error) = attempt.booted_failure.lock().unwrap().clone() {
        return Err(error);
    }
    let app = attempt
        .app
        .upgrade()
        .ok_or_else(|| crate::error::fail("the application was dropped before it booted"))?;
    let container = app.services.container();

    let scoped = Arc::clone(&attempt);
    Context::unowned(app)
        .scope(async move {
            let attempt = &*scoped;
            loop {
                let index = *attempt.next_provider.lock().unwrap();
                let Some(provider) = attempt.providers.iter().nth(index) else {
                    break;
                };
                run_hook(|| provider.provider.boot(&container))
                    .await
                    .map_err(|error| error.for_boot(format!("booting `{}` failed", provider.name)))?;
                *attempt.next_provider.lock().unwrap() = index + 1;
            }

            loop {
                let booted = {
                    let mut slots = attempt.booted.lock().unwrap();
                    let Some(slot) = slots.iter_mut().find(|slot| slot.is_some()) else {
                        break;
                    };
                    slot.take().unwrap()
                };
                if let Err(error) = run_hook(|| booted(container.clone())).await {
                    let error = error.for_boot("booting the application failed");
                    *attempt.booted_failure.lock().unwrap() = Some(error.clone());
                    return Err(error);
                }
            }

            container
                .resolve::<CacheManager>()
                .await
                .and_then(|cache| cache.check_default_store())
                .map_err(|error| error.for_boot("booting the application failed"))
        })
        .await
}

async fn run_hook<'a>(hook: impl FnOnce() -> BoxFuture<'a, Result<()>>) -> Result<()> {
    panic::catch(async move { hook().await }).await
}

impl fmt::Debug for Boot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Boot")
            .field("booted", &self.is_ready())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::Application;
    use crate::config::Env;
    use crate::container::Container;
    use crate::error::Result;
    use crate::foundation::ServiceProvider;

    #[tokio::test]
    async fn the_boot_lets_go_of_the_application_once_its_done() {
        let app = Application::configure().replace_env(Env::default()).create();
        app.boot().await.unwrap();
        let shared = Arc::downgrade(&app.shared);

        drop(app);

        assert!(shared.upgrade().is_none(), "the application is freed");
    }

    struct FlakyProvider {
        attempts: Arc<AtomicUsize>,
    }

    impl ServiceProvider for FlakyProvider {
        async fn boot(&self, _app: &Container) -> Result<()> {
            if self.attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err(crate::error::fail("transient boot failure"));
            }
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_failed_boot_is_retried_instead_of_replaying_the_error_forever() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let app = Application::configure()
            .replace_env(Env::default())
            .with_providers(|providers| {
                providers.add(FlakyProvider {
                    attempts: Arc::clone(&attempts),
                });
            })
            .create();

        assert!(app.boot().await.is_err(), "the first boot fails");
        app.boot().await.expect("the second boot retries and succeeds");
        assert_eq!(attempts.load(Ordering::SeqCst), 2, "the provider boot hook ran again");
        app.boot().await.expect("a booted application stays booted");
        assert_eq!(attempts.load(Ordering::SeqCst), 2, "no third run once ready");
    }
}
