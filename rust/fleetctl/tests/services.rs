use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Output};
use tatbot_bus::{Envelope, Liveliness, Producer, Stamp, service::ServiceLease, transport::Bus};
use zenoh::Wait;
fn local_router() -> (zenoh::Session, String) {
    let socket = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("tcp/{}", socket.local_addr().unwrap());
    let mut config = zenoh::Config::default();
    config.insert_json5("mode", "\"router\"").unwrap();
    config
        .insert_json5("scouting/multicast/enabled", "false")
        .unwrap();
    config
        .insert_json5(
            "listen/endpoints",
            &serde_json::to_string(&[&endpoint]).unwrap(),
        )
        .unwrap();
    drop(socket);
    (zenoh::open(config).wait().unwrap(), endpoint)
}
fn fleetctl(endpoint: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_fleetctl"));
    command.args(["--connect", endpoint]);
    command.env("TATBOT_BUS_CREDENTIALS", ""); // the test router takes none
    command
}
#[track_caller]
fn assert_cli_error(result: Output, case: &str, reason: &str) {
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(5), "{case}: {stderr}");
    assert!(
        stderr.contains(reason),
        "{case}: expected {reason:?} in {stderr:?}"
    );
    assert!(result.stdout.is_empty(), "{case}: {result:?}");
}
fn test_producer(sha: &str) -> Producer {
    Producer {
        node: "test".into(),
        pid: 1,
        sha: sha.into(),
        run_id: "test".into(),
    }
}
fn full_device() -> std::fs::File {
    std::fs::File::options()
        .write(true)
        .open("/dev/full")
        .unwrap()
}
#[test]
fn services_reports_a_failed_output_write() {
    let (_router, endpoint) = local_router();
    let result = fleetctl(&endpoint)
        .arg("services")
        .stdout(full_device())
        .output()
        .unwrap();
    assert_cli_error(result, "services report output", "write service report");
}
#[test]
fn failed_diagnostic_write_preserves_the_exit_code() {
    let result = Command::new(env!("CARGO_BIN_EXE_fleetctl"))
        .arg("services")
        .stderr(full_device())
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(5));
    assert!(result.stdout.is_empty());
}
#[test]
fn completed_reply_stream_is_success_but_duplicate_is_refused() {
    let (_router, endpoint) = local_router();
    let bus = Bus::open_with(std::slice::from_ref(&endpoint), None).unwrap();
    let producer = test_producer("test-sha");
    let _lease = ServiceLease::declare(&bus, producer.clone(), "camera", vec![]).unwrap();
    let mut command = fleetctl(&endpoint);
    command.args([
        "services",
        "--expected-sha",
        "test-sha",
        "--require",
        "test/camera",
    ]);
    let result = command.output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(value["complete"], true);
    let second = Bus::open_with(std::slice::from_ref(&endpoint), None).unwrap();
    let _duplicate = ServiceLease::declare(&second, producer, "camera", vec![]).unwrap();
    let result = command.output().unwrap();
    assert_cli_error(result, "test/camera", "duplicate service producers");
}
#[test]
fn metadata_timeout_after_one_answer_reports_the_timeout() {
    let (_router, endpoint) = local_router();
    let bus = Bus::open_with(std::slice::from_ref(&endpoint), None).unwrap();
    let _lease = ServiceLease::declare(&bus, test_producer("test-sha"), "camera", vec![]).unwrap();
    let _unanswered = bus
        .session
        .declare_queryable("tatbot/alive/test/*")
        .wait()
        .unwrap();
    let result = fleetctl(&endpoint).arg("services").output().unwrap();
    assert_cli_error(
        result,
        "metadata query with a silent responder",
        "tatbot/alive/test/camera: Timeout",
    );
}
#[test]
fn metadata_error_reply_preserves_the_service_key_and_message() {
    let (_router, endpoint) = local_router();
    let bus = Bus::open_with(std::slice::from_ref(&endpoint), None).unwrap();
    let key = "tatbot/alive/test/camera";
    let _token = bus.session.liveliness().declare_token(key).wait().unwrap();
    let _queryable = bus
        .session
        .declare_queryable(key)
        .callback(|q| q.reply_err("metadata unavailable").wait().unwrap())
        .wait()
        .unwrap();
    let result = fleetctl(&endpoint).arg("services").output().unwrap();
    assert_cli_error(result, key, &format!("{key}: metadata unavailable"));
}
#[test]
fn malformed_metadata_identifies_the_service_with_the_decode_error() {
    let (_router, endpoint) = local_router();
    let bus = Bus::open_with(std::slice::from_ref(&endpoint), None).unwrap();
    let key = "tatbot/alive/test/camera";
    let _token = bus.session.liveliness().declare_token(key).wait().unwrap();
    let _queryable = bus
        .session
        .declare_queryable(key)
        .callback(move |q| q.reply(key, "{").wait().unwrap())
        .wait()
        .unwrap();
    let result = fleetctl(&endpoint).arg("services").output().unwrap();
    assert_cli_error(result, key, &format!("{key}: EOF"));
}
/// Runs `advertise` under a `systemctl` that reports the unit active once, then
/// exits `later_code` on every poll after that.
fn advertise_until_systemctl_exits(unit: &str, later_code: u8) -> Output {
    let (_router, endpoint) = local_router();
    let dir = std::env::temp_dir().join(format!(
        "fleetctl-advertise-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let systemctl = dir.join("systemctl");
    std::fs::write(
        &systemctl,
        format!("#!/bin/sh\n[ -e \"$0.seen\" ] && exit {later_code}\n: > \"$0.seen\"\n"),
    )
    .unwrap();
    std::fs::set_permissions(&systemctl, std::fs::Permissions::from_mode(0o755)).unwrap();
    let output = fleetctl(&endpoint)
        .arg("advertise")
        .args(["--node", "test", "--service", "zenohd"])
        .args(["--unit", unit])
        .env("PATH", &dir)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    output
}
#[test]
fn advertise_ends_cleanly_when_the_unit_stops() {
    let result = advertise_until_systemctl_exits(r"camera@left\x2dside.service", 3);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}
#[test]
fn advertise_fails_when_systemctl_cannot_answer_so_its_unit_restarts_it() {
    let result = advertise_until_systemctl_exits("tatbot-zenohd.service", 1);
    assert_cli_error(result, "systemctl exit 1", "systemctl");
}
#[test]
fn advertise_rejects_units_that_systemctl_would_expand_or_mangle() {
    for unit in ["camera@*.service", "camera/left.service", ".service"] {
        let result = advertise_until_systemctl_exits(unit, 3);
        assert_cli_error(result, unit, "invalid supervised unit");
    }
}
#[test]
fn services_rejects_wildcard_liveliness_tokens() {
    let (_router, endpoint) = local_router();
    let bus = Bus::open_with(std::slice::from_ref(&endpoint), None).unwrap();
    let producer = test_producer("test-sha");
    let _lease = ServiceLease::declare(&bus, producer, "camera", vec![]).unwrap();
    let _wildcard = bus
        .session
        .liveliness()
        .declare_token("tatbot/alive/test/*")
        .wait()
        .unwrap();
    let result = fleetctl(&endpoint).arg("services").output().unwrap();
    assert_cli_error(result, "tatbot/alive/test/*", "invalid service key");
}
#[test]
fn services_rejects_wildcard_reply_key_and_empty_sha() {
    for (reply_key, sha) in [
        ("tatbot/alive/test/*", "test-sha"),
        ("tatbot/alive/test/camera", ""),
    ] {
        let (_router, endpoint) = local_router();
        let bus = Bus::open_with(std::slice::from_ref(&endpoint), None).unwrap();
        let _token = bus
            .session
            .liveliness()
            .declare_token("tatbot/alive/test/camera")
            .wait()
            .unwrap();
        let body = serde_json::to_vec(&Envelope {
            schema: "tatbot.liveliness/1".into(),
            producer: test_producer(sha),
            stamp: Stamp {
                mono_ns: 0,
                wall_ns: 0,
                basis: "host".into(),
            },
            seq: 0,
            payload: Liveliness {
                sha: sha.into(),
                schemas: vec![],
                pid: 1,
                started_unix_ms: 0,
                metrics: Default::default(),
            },
        })
        .unwrap();
        let _queryable = bus
            .session
            .declare_queryable("tatbot/alive/test/*")
            .callback(move |q| {
                let _ = q.reply(reply_key, body.clone()).wait();
            })
            .wait()
            .unwrap();
        let result = fleetctl(&endpoint).arg("services").output().unwrap();
        assert_cli_error(
            result,
            reply_key,
            "invalid service provenance: tatbot/alive/test/camera",
        );
    }
}
#[test]
fn services_deduplicates_repeated_missing_requirements() {
    let (_router, endpoint) = local_router();
    let result = fleetctl(&endpoint)
        .args([
            "services",
            "--require",
            "test/zenohd",
            "--require",
            "test/zenohd",
        ])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(5));
    let value: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(value["complete"], false);
    assert_eq!(value["missing"], serde_json::json!(["test/zenohd"]));
}

#[test]
fn router_disconnect_after_metadata_reply_fails_discovery() {
    let (router, endpoint) = local_router();
    let key = "tatbot/alive/test/camera";
    let _token = router.liveliness().declare_token(key).wait().unwrap();
    let queryable = router.declare_queryable(key).wait().unwrap();
    let child = fleetctl(&endpoint)
        .arg("services")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let query = queryable
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap()
        .unwrap();
    let body = serde_json::json!({
        "schema": "tatbot.liveliness/1",
        "producer": test_producer("test-sha"),
        "payload": {"sha": "test-sha", "schemas": [], "pid": 1, "started_unix_ms": 0},
        "stamp": {"mono_ns": 0, "wall_ns": 0, "basis": "host"},
        "seq": 0,
    });
    query.reply(key, body.to_string()).wait().unwrap();
    // Hold the query open so an ordinary final reply cannot finish the scan.
    router.close().wait().unwrap();
    drop(query);
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(5), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(!output.stderr.is_empty(), "{output:?}");
}
