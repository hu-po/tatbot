//! One fleet overhead fiducial constellation observer on the overhead camera's node.
//! Each turn it passes the newest overhead RGB-D set to the Python AprilTag `36h11`
//! observer as a digest-bound capture and publishes the reply as
//! `tatbot.overhead-corners/1` on `tatbot/tracking/constellation/overhead`: world-frame
//! 3D marker corners lifted from aligned D555 depth, or a lost result with its reason.
//! No camera backend, no arm, no motion authority.
use anyhow::Result;
use clap::Parser;
use std::time::Duration;
use tatbot_bus::{Envelope, Producer};
use trackd::supervisor::{ObserverAdapter, SupervisorArgs, run};

#[path = "constellationd/constellation.rs"]
mod constellation;

const TOPIC: &str = "tatbot/tracking/constellation/overhead";
const READY: Duration = Duration::from_secs(30);

struct ConstellationAdapter;

impl ObserverAdapter for ConstellationAdapter {
    fn service_name(&self) -> &'static str {
        "constellationd"
    }
    fn schema(&self) -> &'static str {
        constellation::SCHEMA
    }
    fn topic(&self) -> &'static str {
        TOPIC
    }
    fn ready_timeout(&self) -> Duration {
        READY
    }
    fn published_metric(&self) -> &'static str {
        "published_constellations"
    }
    fn measured_metric(&self) -> &'static str {
        "measured_constellations"
    }
    fn support_metric(&self) -> &'static str {
        "marker_count"
    }
    fn support_value(&self, payload: &serde_json::Value) -> f64 {
        payload["marker_count"].as_f64().unwrap_or(0.0)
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
        constellation::envelope(reply, bundle_id, producer, seq, set_ns, basis)
    }
}

fn main() -> Result<()> {
    run(SupervisorArgs::parse(), &ConstellationAdapter)
}
