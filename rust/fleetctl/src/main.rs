//! Fleet service presence on the bus: `advertise` holds a liveliness token
//! while a supervised unit is active, `services` lists and checks them.
//! No arm or serial device can be opened here.
use anyhow::Context;
use clap::{Parser, Subcommand};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::process::ExitCode;
use std::time::Duration;
use tatbot_bus::{Envelope, Liveliness, Producer, service::ServiceLease, transport::Bus};
use zenoh::{Wait, handlers::FifoChannelHandler, query::Reply, sample::Sample};
const SERVICE_KEYS: &str = "tatbot/alive/*/*";
const SYSTEMCTL_NOT_ACTIVE: i32 = 3;
const SYSTEMCTL_NO_SUCH_UNIT: i32 = 4;
const EXIT_OK: u8 = 0;
const EXIT_SHA_MISMATCH: u8 = 3;
const EXIT_UNAVAILABLE: u8 = 5;
#[derive(Parser)]
struct Args {
    #[arg(long)]
    connect: Vec<String>,
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Services {
        #[arg(long)]
        expected_sha: Option<String>,
        #[arg(long)]
        require: Vec<String>,
    },
    Advertise {
        #[arg(long)]
        node: String,
        #[arg(long)]
        service: String,
        #[arg(long)]
        unit: String,
    },
}
fn literal_service_unit(unit: &str) -> bool {
    let Some(name) = unit.strip_suffix(".service") else {
        return false;
    };
    !name.is_empty()
        && !name.starts_with('-')
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_.:@\\".contains(&c))
}
fn literal_service_segment(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_".contains(&c))
}
fn service_key_parts(key: &str) -> Option<(&str, &str)> {
    let rest = key.strip_prefix("tatbot/alive/")?;
    let (node, service) = rest.split_once('/')?;
    (literal_service_segment(node) && literal_service_segment(service)).then_some((node, service))
}
/// Whether systemd reports `unit` active. An error means it gave no answer,
/// which must end `advertise` as a failure: its own unit restarts only on one.
fn unit_active(unit: &str) -> anyhow::Result<bool> {
    let status = std::process::Command::new("systemctl")
        .args(["is-active", "--quiet", unit])
        .status()
        .context("systemctl is-active")?;
    match status.code() {
        Some(0) => Ok(true),
        Some(SYSTEMCTL_NOT_ACTIVE | SYSTEMCTL_NO_SUCH_UNIT) => Ok(false),
        _ => anyhow::bail!("systemctl is-active {unit}: {status}"),
    }
}
fn advertise(bus: &Bus, node: &str, service: &str, unit: &str) -> anyhow::Result<()> {
    anyhow::ensure!(literal_service_unit(unit), "invalid supervised unit");
    anyhow::ensure!(unit_active(unit)?, "supervised service is not active");
    let _lease = ServiceLease::declare(
        bus,
        Producer::this_process(node, "fleetctl"),
        service,
        Vec::new(),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    while unit_active(unit)? {
        std::thread::sleep(Duration::from_secs(1));
    }
    Ok(())
}
fn service_sample(reply: Reply, key: &str) -> anyhow::Result<Sample> {
    reply.into_result().map_err(|e| {
        anyhow::anyhow!(
            "service discovery failed for {key}: {}",
            String::from_utf8_lossy(&e.payload().to_bytes())
        )
    })
}
fn next_service_key(replies: &FifoChannelHandler<Reply>) -> anyhow::Result<Option<String>> {
    let reply = match replies.recv_timeout(Duration::from_secs(3)) {
        Ok(Some(reply)) => reply,
        Ok(None) => anyhow::bail!("service discovery timed out"),
        // Zenoh's FIFO returns a receive error when the query closes the channel.
        Err(_) => return Ok(None),
    };
    let sample = service_sample(reply, SERVICE_KEYS)?;
    Ok(Some(sample.key_expr().as_str().to_owned()))
}
fn list_services(bus: &Bus, expected_sha: Option<&str>, require: &[String]) -> anyhow::Result<u8> {
    let link = bus
        .watch_client_link()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let replies = bus
        .session
        .liveliness()
        .get(SERVICE_KEYS)
        .timeout(Duration::from_secs(2))
        .wait()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut check_sha_by_key = BTreeMap::new();
    while let Some(key) = next_service_key(&replies)? {
        check_sha_by_key.insert(key, require.is_empty());
    }
    let mut services = Vec::new();
    let mut mismatches = Vec::new();
    let mut missing = Vec::new();
    for name in require {
        match check_sha_by_key.get_mut(&format!("tatbot/alive/{name}")) {
            Some(check_sha) => *check_sha = true,
            None if !missing.contains(&name) => missing.push(name),
            None => {}
        }
    }
    for (key, check_sha) in check_sha_by_key {
        let value = read_service_metadata(bus, &key)?;
        if check_sha && expected_sha.is_some_and(|sha| value.payload.sha != sha) {
            mismatches.push(key.clone());
        }
        services.push(serde_json::json!({"key":key,"value":value}));
    }
    link.check()
        .map_err(|e| anyhow::anyhow!("service discovery interrupted: {e}"))?;
    let exit_code = if !mismatches.is_empty() {
        EXIT_SHA_MISMATCH
    } else if !missing.is_empty() {
        EXIT_UNAVAILABLE
    } else {
        EXIT_OK
    };
    let report = serde_json::json!({
        "schema": "tatbot.services/1",
        "services": services,
        "missing": missing,
        "sha_mismatches": mismatches,
        "complete": exit_code == EXIT_OK,
    });
    let json = serde_json::to_string_pretty(&report)?;
    writeln!(io::stdout().lock(), "{json}").context("write service report")?;
    Ok(exit_code)
}
fn run() -> anyhow::Result<u8> {
    let args = Args::parse();
    anyhow::ensure!(!args.connect.is_empty(), "explicit bus endpoint required");
    let bus = Bus::open(&args.connect).map_err(|e| anyhow::anyhow!("{e}"))?;
    match &args.command {
        Command::Advertise {
            node,
            service,
            unit,
        } => {
            advertise(&bus, node, service, unit)?;
            Ok(EXIT_OK)
        }
        Command::Services {
            expected_sha,
            require,
        } => list_services(&bus, expected_sha.as_deref(), require),
    }
}
fn query_service_sample(bus: &Bus, key: &str) -> anyhow::Result<Sample> {
    let replies = bus
        .session
        .get(key)
        .target(zenoh::query::QueryTarget::All)
        .consolidation(zenoh::query::ConsolidationMode::None)
        .timeout(Duration::from_secs(2))
        .wait()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut only_sample = None;
    for reply in replies {
        let sample = service_sample(reply, key)?;
        anyhow::ensure!(only_sample.is_none(), "duplicate service producers: {key}");
        only_sample = Some(sample);
    }
    only_sample.with_context(|| format!("liveliness metadata unavailable: {key}"))
}
fn read_service_metadata(bus: &Bus, key: &str) -> anyhow::Result<Envelope<Liveliness>> {
    let (node, _) =
        service_key_parts(key).ok_or_else(|| anyhow::anyhow!("invalid service key: {key}"))?;
    let sample = query_service_sample(bus, key)?;
    anyhow::ensure!(
        sample.key_expr().as_str() == key,
        "invalid service provenance: {key}"
    );
    let value: Envelope<Liveliness> = serde_json::from_slice(&sample.payload().to_bytes())
        .with_context(|| format!("invalid service metadata for {key}"))?;
    anyhow::ensure!(
        value.schema == "tatbot.liveliness/1"
            && !value.payload.sha.is_empty()
            && value.payload.sha == value.producer.sha
            && value.payload.pid == value.producer.pid
            && value.producer.node == node,
        "invalid service provenance: {key}"
    );
    Ok(value)
}
fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            // Callers read a failure's reason from stderr; stdout carries only results.
            let _ = writeln!(io::stderr().lock(), "fleetctl: {e:#}");
            ExitCode::from(EXIT_UNAVAILABLE)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenoh::handlers::{FifoChannel, IntoHandler};

    #[test]
    fn discovery_error_is_not_an_empty_service_list() {
        let bus = Bus::open(&[]).unwrap();
        let key = "tatbot/alive/test/camera";
        let _unanswered = bus.session.declare_queryable(key).wait().unwrap();
        let replies = bus
            .session
            .get(key)
            .timeout(Duration::from_millis(50))
            .wait()
            .unwrap();

        let err = next_service_key(&replies).unwrap_err();
        assert!(err.to_string().contains("Timeout"), "{err}");
    }

    #[test]
    fn discovery_requires_the_reply_channel_to_finish() {
        let (_sender, replies) = FifoChannel::default().into_handler();
        let err = next_service_key(&replies).unwrap_err();
        assert!(err.to_string().contains("timed out"), "{err}");
    }
}
