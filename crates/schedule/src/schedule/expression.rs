use cronexpr::Crontab;
use jiff::tz::TimeZone;
use jiff::{Timestamp, ZonedDateTime};

pub(super) struct Expression(Vec<Crontab>);

impl Expression {
    pub(super) fn parse(fields: &[String; 5]) -> Result<Self, String> {
        let parse = |fields: &[String; 5]| {
            cronexpr::parse_crontab(&format!("{} UTC", fields.join(" "))).map_err(|error| error.to_string())
        };

        // Separate restricted day fields so wildcard steps retain union semantics...
        if fields[2] != "*" && fields[4] != "*" {
            let mut month_days = fields.clone();
            "*".clone_into(&mut month_days[4]);
            let mut week_days = fields.clone();
            "*".clone_into(&mut week_days[2]);
            Ok(Self(vec![parse(&month_days)?, parse(&week_days)?]))
        } else {
            Ok(Self(vec![parse(fields)?]))
        }
    }

    pub(super) fn matches(&self, timestamp: Timestamp) -> bool {
        self.0.iter().any(|expression| match expression.matches(timestamp) {
            Ok(matches) => matches,
            Err(error) => {
                // An evaluation error isn't a non-match: a task whose expression
                // can't be evaluated would otherwise silently never run, with
                // nothing anywhere saying why...
                tracing::warn!(
                    target: crate::foundation::telemetry::SCHEDULE_TARGET,
                    %error,
                    %timestamp,
                    "A cron expression couldn't be evaluated, so the task is treated as not due"
                );
                false
            }
        })
    }

    pub(super) fn next(&self, timestamp: Timestamp) -> Option<ZonedDateTime> {
        let next = self
            .0
            .iter()
            .filter_map(|expression| match expression.find_next(timestamp) {
                Ok(next) => Some(next),
                Err(error) => {
                    tracing::warn!(
                        target: crate::foundation::telemetry::SCHEDULE_TARGET,
                        %error,
                        %timestamp,
                        "A cron expression couldn't be evaluated, so it has no next run"
                    );
                    None
                }
            })
            .map(|next| next.timestamp())
            .min()?;

        Some(next.to_zoned_datetime(TimeZone::UTC))
    }
}
