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
#[cfg(test)]
mod tests {
    use super::*;

    fn query_service(bus: &Bus, key: &str, timeout_secs: u64) -> Envelope<Liveliness> {
        let reply = bus
            .session
            .get(key)
            .wait()
            .unwrap()
            .recv_timeout(std::time::Duration::from_secs(timeout_secs))
            .unwrap()
            .unwrap();
        serde_json::from_slice(&reply.result().unwrap().payload().to_bytes()).unwrap()
    }

    #[test]
    fn nonfinite_metrics_do_not_hide_service_provenance() {
        let bus = Bus::open(&[]).unwrap();
        let producer = Producer::this_process("test", "tracker");
        let lease = ServiceLease::declare(&bus, producer.clone(), "tracker", vec![]).unwrap();
        *lease.metrics.lock().unwrap() = std::collections::BTreeMap::from([
            ("frames".into(), 12.0),
            ("latency".into(), f64::NAN),
            ("rate".into(), f64::INFINITY),
        ]);
        let body = query_service(&bus, "tatbot/alive/test/tracker", 2);
        assert_eq!(body.producer, producer);
        assert_eq!(
            body.payload.metrics,
            std::collections::BTreeMap::from([("frames".into(), 12.0)])
        );
    }

    #[test]
    fn poisoned_metrics_lock_does_not_hide_service_provenance() {
        let bus = Bus::open(&[]).unwrap();
        let producer = Producer::this_process("test", "tracker");
        let lease = ServiceLease::declare(&bus, producer.clone(), "tracker", vec![]).unwrap();
        let metrics = Arc::clone(&lease.metrics);
        assert!(
            std::thread::spawn(move || {
                let mut readings = metrics.lock().unwrap();
                readings.insert("frames".into(), 12.0);
                panic!("metrics writer crashed");
            })
            .join()
            .is_err()
        );
        assert!(lease.metrics.is_poisoned());
        let body = query_service(&bus, "tatbot/alive/test/tracker", 2);
        assert_eq!(body.producer, producer);
        assert!(body.payload.metrics.is_empty());
    }

    #[test]
    fn routed_clients_discover_presence_and_provenance() {
        let mut config = zenoh::Config::default();
        config
            .insert_json5("scouting/gossip/enabled", "false")
            .unwrap();
        let (_router, endpoints) = crate::tests::local_router(config);
        let publisher = Bus::open_with(&endpoints, None).unwrap();
        let _lease = ServiceLease::declare(
            &publisher,
            Producer {
                node: "test".into(),
                pid: 1,
                sha: "routed-sha".into(),
                run_id: "test".into(),
            },
            "viewer",
            vec![],
        )
        .unwrap();
        let client = Bus::open_with(&endpoints, None).unwrap();
        let replies = client
            .session
            .liveliness()
            .get("tatbot/alive/*/*")
            .timeout(std::time::Duration::from_secs(2))
            .wait()
            .unwrap();
        let sample = replies
            .recv_timeout(std::time::Duration::from_secs(3))
            .unwrap()
            .unwrap();
        assert_eq!(
            sample.result().unwrap().key_expr().as_str(),
            "tatbot/alive/test/viewer"
        );
        let body = query_service(&client, "tatbot/alive/test/viewer", 3);
        assert_eq!(body.payload.sha, "routed-sha");
    }
    #[test]
    fn token_and_sha_query_have_the_same_lifetime() {
        let bus = Bus::open(&[]).unwrap();
        let observer = bus
            .session
            .liveliness()
            .declare_subscriber("tatbot/alive/*/*")
            .wait()
            .unwrap();
        let lease = ServiceLease::declare(
            &bus,
            Producer {
                node: "mock".into(),
                pid: 1,
                sha: "test-sha".into(),
                run_id: "test".into(),
            },
            "visiond",
            vec!["tatbot.frame-set/1".into()],
        )
        .unwrap();
        let sample = observer
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap()
            .unwrap();
        assert_eq!(sample.kind(), zenoh::sample::SampleKind::Put);
        let body = query_service(&bus, "tatbot/alive/mock/visiond", 2);
        assert_eq!(body.payload.sha, "test-sha");
        drop(lease);
        assert_eq!(
            observer
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap()
                .unwrap()
                .kind(),
            zenoh::sample::SampleKind::Delete
        );
    }
}
