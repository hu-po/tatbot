//! Build and stage the same static executable for each relay role. The
//! keyboard, probe, machine and e-stop have independent systemd services.
use super::{
    Result, Runner, Target,
    owner::{self, bad},
    token, transport,
};
use crate::{EXIT_USAGE, EXIT_WRONG_NODE, nodes, profiles, ros_plans::general, shell_join};
use serde_json::Value;
use std::{fs, net::Ipv4Addr, path::Path};

fn usage(message: impl Into<String>) -> super::Failure {
    (EXIT_USAGE, message.into())
}
pub(super) fn target(r: &Runner, role: &str, name: &str) -> Result<Target> {
    let map = nodes::load_nodes(&r.ctx.repo);
    let node = transport::owner(&map, role)?;
    let ssh = if node == r.ctx.node {
        None
    } else {
        Some(
            nodes::ssh_target(&map, &node)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    (
                        EXIT_WRONG_NODE,
                        format!("{node} has no ssh target in config/nodes.json"),
                    )
                })?
                .to_owned(),
        )
    };
    Ok(Target {
        node,
        ssh,
        root_arg: format!("~/tatbot-{name}-relay"),
        root: format!("$HOME/tatbot-{name}-relay"),
        lane: None,
        units: vec![],
        production: false,
    })
}
pub(super) fn machine_relay(root: &Path) -> Result<Value> {
    let text = fs::read(root.join("config/palette_geometry.json")).map_err(bad)?;
    let data: Value = serde_json::from_slice(&text).map_err(bad)?;
    let matches = data["palettes"]
        .as_object()
        .ok_or_else(|| bad("missing palette registry"))?
        .values()
        .map(|entry| &entry["relay"])
        .filter(|relay| relay["machine"].as_str().is_some_and(|v| !v.is_empty()))
        .collect::<Vec<_>>();
    let [relay] = matches.as_slice() else {
        return Err(bad("expected one palette carrying the machine relay"));
    };
    Ok((*relay).clone())
}
pub(super) fn config(repo: &Path) -> Result<Value> {
    owner::yaml(&repo.join("ros/tatbot_bringup/config/stack.yaml"))
}
pub(super) fn role(relay: &Value) -> Result<&str> {
    relay["role"]
        .as_str()
        .ok_or_else(|| bad("missing relay role"))
}
fn supply_args(ns: &Value, stack: &Value, json: bool) -> Result<Vec<String>> {
    let action = token(&ns["action"]);
    let mut args = vec![action.clone()];
    if action == "on" && ns["volts"].as_str().is_none_or(str::is_empty) {
        let supply = &stack["machine"]["supply"];
        let setting = |key: &str, fallback: f64| -> Result<String> {
            if supply[key].is_null() {
                return Ok(general(fallback));
            }
            let value = token(&supply[key]).parse::<f64>().map_err(bad)?;
            Ok(general(value))
        };
        args.extend([
            "--volts".to_owned(),
            setting("volts", 6.5)?,
            "--amps".to_owned(),
            if ns["amps"].as_str().is_some_and(|s| !s.is_empty()) {
                token(&ns["amps"])
            } else {
                setting("amps", 1.5)?
            },
        ]);
    } else {
        for key in ["volts", "amps", "hz", "seconds"] {
            if !ns[key].is_null() && ns[key] != "" {
                args.extend([format!("--{key}"), token(&ns[key])]);
            }
        }
    }
    if json && action == "status" {
        args.push("--json".into());
    }
    Ok(args)
}

pub(super) fn supply(r: &mut Runner, ns: &Value) -> Result<i32> {
    let relay = machine_relay(&r.ctx.repo)?;
    let t = target(r, role(&relay)?, "machine")?;
    let stack = if ns["action"] == "on" && ns["volts"].is_null() {
        config(&r.ctx.repo)?
    } else {
        Value::Null
    };
    let args = supply_args(ns, &stack, r.ctx.json || ns["json"] == true)?;
    let script = format!("{}/tatbot-relay supply {}", t.root, shell_join(&args));
    r.step("supply", &t.host(&script, false), None, false)?;
    Ok(0)
}

fn stage(r: &mut Runner, t: &Target) -> Result<()> {
    let arch = r.step("relay architecture", &t.host("uname -m", false), None, true)?;
    let arch = if r.ctx.dry_run {
        "<relay-architecture>"
    } else {
        arch.trim()
    };
    if !r.ctx.dry_run && !matches!(arch, "aarch64" | "x86_64") {
        return Err(usage(format!(
            "unsupported Linux relay architecture {arch:?}"
        )));
    }
    let triple = format!("{arch}-unknown-linux-musl");
    let rust = r.ctx.repo.join("rust");
    let dest = rust.join("target");
    r.step(
        "relay toolchain",
        &[
            "rustup".into(),
            "target".into(),
            "add".into(),
            triple.clone(),
        ],
        None,
        false,
    )?;
    let build = vec![
        "cargo".into(),
        "build".into(),
        "--manifest-path".into(),
        rust.join("Cargo.toml").display().to_string(),
        "--locked".into(),
        "--target-dir".into(),
        dest.display().to_string(),
        "--target".into(),
        triple.clone(),
        "--config".into(),
        format!("target.{triple}.linker=\"rust-lld\""),
        "--release".into(),
        "-p".into(),
        "tatbot-relay".into(),
    ];
    r.step("relay build", &build, None, false)?;
    r.step(
        "dir",
        &t.host(&format!("mkdir -p {}", t.root), false),
        None,
        false,
    )?;
    let binary = dest.join(triple).join("release/tatbot-relay");
    let copy = if t.ssh.is_some() { "scp" } else { "cp" };
    r.step(
        "relay binary",
        &[
            copy.into(),
            binary.display().to_string(),
            t.dest(".relay.new"),
        ],
        None,
        false,
    )?;
    let verify = format!(
        "cd {} && chmod 755 .relay.new && ./.relay.new --help >/dev/null && mv -f .relay.new tatbot-relay",
        t.root
    );
    r.step("verify relay", &t.host(&verify, false), None, false)?;
    Ok(())
}

fn destination(input: &str) -> Result<()> {
    let (host, port) = input
        .rsplit_once(':')
        .ok_or_else(|| usage("destination must be HOST:PORT"))?;
    if host.is_empty()
        || !host
            .bytes()
            .all(|v| v.is_ascii_alphanumeric() || b".-_".contains(&v))
        || !port.parse::<u16>().is_ok_and(|v| v > 0)
    {
        return Err(usage(format!("invalid relay destination {input:?}")));
    }
    Ok(())
}

fn estop_dests(repo: &Path, stack: &Value, relay: &Value) -> Result<Vec<String>> {
    let map = nodes::load_nodes(repo);
    let mut out = Vec::new();
    if let Some(host) = owner::role_lan(&map, "ros") {
        out.push(format!("{host}:7640"));
    }
    if let Ok(profile) = profiles::load_profile(repo, None)
        && let Some(uri) = profile.raw["driver"]["estop_device"]
            .as_str()
            .and_then(|d| d.strip_prefix("udp://"))
    {
        let authority = uri.split(['?', '/', '#']).next().unwrap_or_default();
        let port = authority
            .rsplit_once(':')
            .map(|(_, n)| n.parse::<u16>())
            .transpose()
            .map_err(bad)?
            .unwrap_or(7640);
        for name in nodes::nodes_with(&map, "estop") {
            let host = map[&name]
                .lan
                .as_deref()
                .ok_or_else(|| usage(format!("{name} has no lan for its e-stop reader")))?;
            let addr = format!("{host}:{port}");
            if !out.contains(&addr) {
                out.push(addr);
            }
        }
    }
    if !relay["machine"].is_null() {
        out.push(format!(
            "127.0.0.1:{}",
            stack["machine"]["estop_port"].as_u64().unwrap_or(7643)
        ));
    }
    Ok(out)
}

struct Unit {
    name: &'static str,
    role: String,
    args: String,
    udev: bool,
    description: Option<&'static str>,
}

fn relay_unit(r: &mut Runner, arm: &Target, ns: &Value) -> Result<Unit> {
    let map = nodes::load_nodes(&r.ctx.repo);
    let lan = owner::role_lan(&map, "ros");
    let addr = || {
        lan.as_deref()
            .ok_or_else(|| usage("the ros node has no lan in config/nodes.json"))
    };
    let bind = ns["bind"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<Ipv4Addr>())
        .transpose()
        .map_err(|_| usage("--bind wants the relay node's IPv4 source address"))?;
    let stack = config(&r.ctx.repo)?;
    if ns["keys"] == true {
        let port = stack["keypad"]["port"].as_u64().unwrap_or(0);
        if port == 0 {
            return Err(usage(
                "keypad.port is 0: the stack runs no keypad node to send keys to",
            ));
        }
        return Ok(Unit {
            name: "keys",
            role: "station".into(),
            args: format!("--dest {}:{port}", addr()?),
            udev: false,
            description: None,
        });
    }
    if ns["machine"] == true {
        let relay = machine_relay(&r.ctx.repo)?;
        let machine = &stack["machine"];
        let pin = token(&relay["machine"]);
        let listen = machine["port"].as_u64().unwrap_or(7642);
        let stop = machine["estop_port"].as_u64().unwrap_or(7643);
        let timeout = machine["timeout_s"].as_f64().unwrap_or(0.2);
        return Ok(Unit {
            name: "machine",
            role: role(&relay)?.into(),
            args: format!(
                "--machine {pin} --from {} --listen {listen} --estop-port {stop} --timeout {timeout}",
                addr()?
            ),
            udev: false,
            description: Some("tatbot tattoo machine switch (MCH1 -> GPIO)"),
        });
    }
    let palette = owner::fitted(r, arm)?;
    let relay = &palette.relay;
    let probe = ns["probe"] == true;
    let line = token(&relay[if probe { "probe" } else { "estop" }]);
    if probe && line == "usb" {
        return Err(usage(format!(
            "{}'s probe is on its Pico with the e-stop: 'tatbot ros relay-install' installs the one relay for both",
            palette.revision
        )));
    }
    let level = token(&relay["probe_touched"]);
    let mut args = if probe {
        format!("--probe {line} --probe-touched {level}")
    } else if line == "usb" {
        "--device /dev/tatbot-estop".to_owned()
    } else {
        format!("--gpio {line}")
    };
    let mut dests: Vec<_> = ns["dest"]
        .as_array()
        .into_iter()
        .flatten()
        .map(token)
        .collect();
    if dests.is_empty() {
        dests = if probe {
            vec![format!("{}:7641", addr()?)]
        } else {
            estop_dests(&r.ctx.repo, &stack, relay)?
        };
    }
    if dests.is_empty() {
        return Err(usage("no --dest and no configured relay destinations"));
    }
    for dest in dests {
        destination(&dest)?;
        args.push_str(&format!(" --dest {dest}"));
    }
    if !probe && relay["probe"] == "usb" {
        if let Some(host) = lan {
            args.push_str(&format!(" --probe-dest {host}:7641"));
        }
        args.push_str(&format!(" --probe-touched {level}"));
    }
    if let Some(ip) = bind {
        args.push_str(&format!(" --bind {ip}"));
    }
    Ok(Unit {
        name: if probe { "probe" } else { "estop" },
        role: role(relay)?.into(),
        args,
        udev: line == "usb",
        description: probe.then_some("tatbot station probe relay (PRB1 -> UDP)"),
    })
}

pub(super) fn install(r: &mut Runner, arm: &Target, ns: &Value) -> Result<i32> {
    let spec = relay_unit(r, arm, ns)?;
    let t = target(r, &spec.role, spec.name)?;
    let args = spec.args;
    if !args
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || b"-_ .:/".contains(&c))
    {
        return Err(usage("invalid character in relay arguments"));
    }
    let dir = &t.root;
    let unit = format!("tatbot-{}-relay.service", spec.name);
    let template = if spec.name == "keys" {
        "ros/tatbot_keys_relay/tatbot-keys-relay.service.in"
    } else {
        "ros/tatbot_estop_relay/tatbot-estop-relay.service.in"
    };
    let filename = template.rsplit('/').next().unwrap();
    let description = spec
        .description
        .map(|d| format!("-e \"s|^Description=.*|Description={d}|\" "))
        .unwrap_or_default();
    r.say(&format!(
        "# {} relay on {}: {}/tatbot-relay {args}",
        spec.name, t.node, t.root_arg
    ));
    let text = fs::read(r.ctx.repo.join(template)).map_err(bad)?;
    stage(r, &t)?;
    r.step(
        &format!("copy {filename}"),
        &t.host(&format!("cat > {dir}/{filename}"), false),
        Some(&text),
        false,
    )?;
    if spec.udev {
        let rule = "99-tatbot-estop.rules";
        let data = fs::read(r.ctx.repo.join("config/udev").join(rule)).map_err(bad)?;
        r.step(
            "copy udev",
            &t.host(&format!("cat > {dir}/{rule}"), false),
            Some(&data),
            false,
        )?;
        let command = format!(
            "sudo install -m 644 {dir}/{rule} /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger --subsystem-match=tty && (ls -l /dev/tatbot-estop 2>/dev/null || echo 'no /dev/tatbot-estop yet: plug the Pico in')"
        );
        r.step("udev", &t.host(&command, false), None, false)?;
    }
    let command = format!(
        r#"sed -e "s|@USER@|$USER|g" -e "s|@DIR@|{dir}|g" -e "s|@ARGS@|{args}|g" {description}{dir}/{filename} | sudo tee /etc/systemd/system/{unit} >/dev/null && sudo systemctl daemon-reload && sudo systemctl enable {unit} && sudo systemctl restart {unit} && sleep 1 && systemctl is-active {unit}"#
    );
    r.step("unit", &t.host(&command, false), None, false)?;
    Ok(0)
}
