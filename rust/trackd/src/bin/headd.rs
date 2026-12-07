//! One fleet head-pose observer on the overhead camera's node. Each turn it
//! passes the newest overhead RGB-D set to the Python MediaPipe estimator as a
//! digest-bound capture and publishes the reply as `tatbot.head-pose/1` on
//! `tatbot/tracking/head/overhead`: a rigid 6-DOF anatomical head frame and its
//! depth-confirmed facial landmarks, or a lost result with its reason. No
//! camera backend, no arm, no motion authority.
use anyhow::Result;
use clap::Parser;
use std::time::Duration;
use tatbot_bus::{Envelope, Producer};
use trackd::supervisor::{ObserverAdapter, SupervisorArgs, run};

#[path = "headd/head.rs"]
mod head;

const TOPIC: &str = "tatbot/tracking/head/overhead";
/// MediaPipe FaceLandmarker loads a ~3.7 MB TFLite task bundle on CPU.
const READY: Duration = Duration::from_secs(60);

struct HeadAdapter;

impl ObserverAdapter for HeadAdapter {
    fn service_name(&self) -> &'static str {
        "headd"
    }
    fn schema(&self) -> &'static str {
        head::SCHEMA
    }
    fn topic(&self) -> &'static str {
        TOPIC
    }
    fn ready_timeout(&self) -> Duration {
        READY
    }
    fn published_metric(&self) -> &'static str {
        "published_heads"
    }
    fn measured_metric(&self) -> &'static str {
        "measured_heads"
    }
    fn support_metric(&self) -> &'static str {
        "landmark_count"
    }
    fn support_value(&self, payload: &serde_json::Value) -> f64 {
        payload["landmark_count"].as_f64().unwrap_or(0.0)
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
        head::envelope(reply, bundle_id, producer, seq, set_ns, basis)
    }
}

fn main() -> Result<()> {
    let args = SupervisorArgs::parse();
    anyhow::ensure!(args.model_dir.is_some(), "headd requires --model-dir");
    run(args, &HeadAdapter)
}
