//! One fleet body observer on the overhead camera's node. Each turn it passes
//! the newest overhead RGB-D set to the Python estimator as a digest-bound
//! capture and publishes the reply as `tatbot.body-pose/2` on
//! `tatbot/tracking/body/overhead`: a skeleton whose joints are each marked
//! visible only where the depth confirmed them, or a lost result with its
//! reason. No camera backend, no arm, no motion authority: a skeleton is a
//! number a consumer compares, never a permission.
use anyhow::Result;
use clap::Parser;
use std::time::Duration;
use tatbot_bus::{Envelope, Producer};
use trackd::supervisor::{ObserverAdapter, SupervisorArgs, run};

#[path = "posed/body.rs"]
mod body;

const TOPIC: &str = "tatbot/tracking/body/overhead";
/// The estimator loads a multi-gigabyte model before its first reply.
const READY: Duration = Duration::from_secs(300);

struct BodyAdapter;

impl ObserverAdapter for BodyAdapter {
    fn service_name(&self) -> &'static str {
        "posed"
    }
    fn schema(&self) -> &'static str {
        body::SCHEMA
    }
    fn topic(&self) -> &'static str {
        TOPIC
    }
    fn ready_timeout(&self) -> Duration {
        READY
    }
    fn published_metric(&self) -> &'static str {
        "published_bodies"
    }
    fn measured_metric(&self) -> &'static str {
        "measured_bodies"
    }
    fn support_metric(&self) -> &'static str {
        "visible_joints"
    }
    fn support_value(&self, payload: &serde_json::Value) -> f64 {
        payload["visible_count"].as_f64().unwrap_or(0.0)
    }
    fn envelope(
        &self,
        reply: &serde_json::Value,
        bundle_id: &str,
        producer: &Producer,
        seq: u64,
        set_ns: i128,
        basis: &str,
    ) -> Result<Envelope<serde_json::Value>> {
        body::envelope(reply, bundle_id, producer, seq, set_ns, basis)
    }
}

fn main() -> Result<()> {
    let args = SupervisorArgs::parse();
    anyhow::ensure!(args.model_dir.is_some(), "posed requires --model-dir");
    run(args, &BodyAdapter)
}
