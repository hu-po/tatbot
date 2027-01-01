//! Liveliness tokens advertise presence. Each query returns the provenance
//! recorded at declaration and the service's current finite metrics. If the metrics lock is
//! poisoned, the service replies with its provenance and an empty metrics map.
//! Capture or tracking freshness is a separate data guard, never inferred here.
use crate::{Envelope, Liveliness, Producer, Stamp, transport::Bus};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use zenoh::Wait;

pub struct ServiceLease {
    /// Current service readings. Replies include only finite values from an unpoisoned lock.
    pub metrics: Arc<Mutex<BTreeMap<String, f64>>>,
    _token: zenoh::liveliness::LivelinessToken,
    _queryable: zenoh::query::Queryable<()>,
}

fn segment(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_".contains(&c))
}

fn liveliness_envelope(
    producer: Producer,
    schemas: Vec<String>,
) -> zenoh::Result<Envelope<Liveliness>> {
    let started_unix_ms = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64;
    Ok(Envelope {
        schema: "tatbot.liveliness/1".into(),
        payload: Liveliness {
            sha: producer.sha.clone(),
            schemas,
            pid: producer.pid,
            started_unix_ms,
            metrics: BTreeMap::new(),
        },
        producer,
        stamp: Stamp {
            mono_ns: 0,
            wall_ns: started_unix_ms * 1_000_000,
            basis: "host".into(),
        },
        seq: 0,
    })
}

impl ServiceLease {
    pub fn declare(
        bus: &Bus,
        producer: Producer,
        service: &str,
        schemas: Vec<String>,
    ) -> zenoh::Result<Self> {
        if !segment(&producer.node) || !segment(service) || producer.sha.is_empty() {
            return Err("invalid service identity".into());
        }
        let key = format!("tatbot/alive/{}/{}", producer.node, service);
        let body = liveliness_envelope(producer, schemas)?;
        let metrics = Arc::new(Mutex::new(BTreeMap::new()));
        let reply_metrics = Arc::clone(&metrics);
        let reply_key = key.clone();
        let queryable = bus
            .session
            .declare_queryable(key.clone())
            .callback(move |q| {
                let mut value = body.clone();
                if let Ok(readings) = reply_metrics.lock() {
                    value.payload.metrics = readings.clone();
                }
                value.payload.metrics.retain(|_, reading| reading.is_finite());
                if let Ok(json) = serde_json::to_vec(&value) {
                    let _ = q.reply(reply_key.clone(), json).wait();
                }
            })
            .wait()?;
        let token = bus.session.liveliness().declare_token(key).wait()?;
        Ok(Self {
            metrics,
            _token: token,
            _queryable: queryable,
        })
    }
}
