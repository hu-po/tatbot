//! ROS operations owned by this executable. Dry runs use the same code with a
//! buffered writer. A preview can validate local geometry but cannot start a
//! session, contact a target, take a turn or mutate a log.
mod bench;
mod calib;
mod cancel;
mod cartridge;
mod constellation;
mod deploy;
mod draw;
mod files;
mod motion;
mod owner;
mod page;
mod palette;
mod program;
mod program_contract;
mod progress;
mod registration;
mod relay;
mod reports;
mod session;
mod setup;
mod stack;
mod status;
mod stills;
pub(crate) use status::read_local;
mod transport;
mod turn;
mod up;
use crate::{nodes::shell_quote, ros_plans::token};
use std::{collections::BTreeMap, process::Command};
use transport::{Runner, Target};

use crate::registry::{Plan, Verb};
use crate::{Ctx, EXIT_TOOL_FAILED, options};
use serde_json::Value;
use std::io::Write;

// env.sh sets TATBOT_REPO to the deployed repo in both host and container workspaces.
const CLIENT: &str = r#""$TATBOT_REPO"/../install/tatbot_session/lib/tatbot_session/client"#;

type Failure = (i32, String);
type Result<T> = std::result::Result<T, Failure>;

pub(crate) fn owns(verb: &str) -> bool {
    matches!(
        verb,
        "status"
            | "palette"
            | "cartridge"
            | "page"
            | "constellation"
            | "history"
            | "scan-report"
            | "station"
            | "register"
            | "cancel"
            | "decide"
            | "replay"
            | "chain"
            | "turn"
            | "touch"
            | "inspect"
            | "views"
            | "down"
            | "logs"
            | "deploy"
            | "relay-install"
            | "supply"
            | "up"
            | "draw"
            | "calib"
            | "setup"
    )
}

pub(crate) fn plan(ctx: &Ctx, verb: &Verb, ns: &Value) -> Result<Option<Plan>> {
    let palette_probe = verb.verb == "calib" && calib::is_palette_probe(ns);
    if !owns(verb.verb) {
        return Ok(None);
    }
    let mut plan = Plan {
        kind: "native".into(),
        argv: vec![],
        cwd: None,
        env: Default::default(),
        notes: vec![],
    };
    if ctx.dry_run {
        let mut buf = Vec::new();
        let code = match run(
            &mut Runner {
                ctx,
                out: &mut buf,
                env: &plan.env,
                launch: Command::status,
                log: None,
                err: &mut std::io::sink(),
            },
            verb.verb,
            ns,
        ) {
            Ok(code) => code,
            // The source launcher treats unreadable calibration inputs as a
            // failure to build the preview. Option conflicts stay in its notes.
            Err((EXIT_TOOL_FAILED, msg)) if palette_probe => return Err((crate::EXIT_USAGE, msg)),
            Err((code, msg)) => {
                let _ = writeln!(buf, "tatbot ros {}: {msg}", verb.verb);
                code
            }
        };
        plan.notes = String::from_utf8_lossy(&buf)
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| format!("plan   {line}"))
            .collect();
        if code != 0 {
            plan.notes
                .push(format!("the backend's dry run exits {code}"));
        }
    }
    Ok(Some(plan))
}

pub(crate) fn execute(
    ctx: &Ctx,
    verb: &Verb,
    args: &[String],
    env: &BTreeMap<String, String>,
    launch: crate::Launch,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> i32 {
    let ns = match options::parse(verb, args) {
        Ok(ns) => ns,
        Err((code, msg)) => {
            let _ = writeln!(err, "{msg}");
            return code;
        }
    };
    let detached = matches!(verb.verb, "draw" | "setup")
        && session::child(verb.verb)
        && ns["progress"] != true
        && ns["due"] != true
        && ns["wait"].is_null();
    let logged = (verb.verb == "turn" && ns["action"] != "show")
        || matches!(
            verb.verb,
            "down"
                | "deploy"
                | "up"
                | "calib"
                | "relay-install"
                | "supply"
                | "register"
                | "station"
                | "constellation"
        )
        || (verb.verb == "cartridge" && ns["action"] != "status")
        || detached;
    let log = if logged {
        let mut argv = match crate::ros_plans::worker_args(ctx, verb.verb, &ns) {
            Ok(v) => v,
            Err((code, msg)) => {
                let _ = writeln!(err, "{msg}");
                return code;
            }
        };
        if detached {
            argv.retain(|s| s != "--detach");
            argv.insert(1, "--child".into());
        }
        match crate::runlog::RunLog::start(ctx, "ros-cli", &argv, env, err) {
            Ok(log) => Some(log),
            Err(e) => {
                let _ = writeln!(err, "tatbot ros: run log unavailable: {e}");
                if detached {
                    return EXIT_TOOL_FAILED;
                }
                None
            }
        }
    } else {
        None
    };
    let mut runner = Runner {
        ctx,
        env,
        launch,
        out,
        log,
        err,
    };
    let code = match run(&mut runner, verb.verb, &ns) {
        Ok(code) => code,
        Err((code, msg)) => {
            let message = format!("tatbot ros {}: {msg}", verb.verb);
            if let Some(log) = &runner.log {
                log.say(&message);
            }
            if logged && !ctx.json {
                let _ = writeln!(runner.out, "{message}");
            } else {
                let _ = writeln!(runner.err, "{message}");
            }
            code
        }
    };
    if let Some(log) = &mut runner.log {
        log.finish(code, runner.err);
    }
    if detached && verb.verb == "draw" {
        draw::records(&mut runner);
    }
    code
}

fn run(r: &mut Runner, verb: &str, ns: &Value) -> Result<i32> {
    if matches!(verb, "setup" | "draw") && (ns["progress"] == true || !ns["wait"].is_null()) {
        return progress::poll(r.ctx, verb, ns, r.out);
    }
    if verb == "logs" {
        return ros_logs(r, ns);
    }
    if verb == "up" {
        up::validate_lane(ns)?;
    }
    if verb == "setup" && ns["due"] != true {
        setup::validate(ns)?;
    }
    let t = Target::resolve(r.ctx)?;
    match verb {
        "calib" => turn::with_turn(r, &t, verb, |r| calib::run(r, &t, ns)),
        "setup" if ns["due"] == true => setup::due(r, &t, ns),
        "setup" => turn::with_turn(r, &t, verb, |r| {
            if r.ctx.dry_run || session::child(verb) {
                setup::run(r, &t, ns)
            } else {
                setup::start(r, &t, ns)
            }
        }),
        "relay-install" => relay::install(r, &t, ns),
        "supply" if ns["action"] == "bench" => {
            turn::with_turn(r, &t, verb, |r| bench::run(r, &t, ns))
        }
        "supply" if matches!(ns["action"].as_str(), Some("status" | "watch")) => {
            relay::supply(r, ns)
        }
        "supply" => turn::with_turn(r, &t, verb, |r| relay::supply(r, ns)),
        "up" => turn::with_turn(r, &t, verb, |r| up::run(r, &t, ns)),
        "deploy" => turn::with_turn(r, &t, verb, |r| deploy::run(r, &t, ns)),
        "draw" => turn::with_turn(r, &t, verb, |r| {
            if r.ctx.dry_run || session::child(verb) {
                draw::run(r, &t, ns)
            } else {
                session::start(r, &t, verb, ns)
            }
        }),
        "touch" | "inspect" | "views" | "down" => {
            turn::with_turn(r, &t, verb, |r| motion::run(r, &t, verb, ns))
        }
        "turn" => turn::turn(r, &t, ns),
        "status" => status::status(r, &t),
        "cartridge" if ns["action"] == "fit" => {
            turn::with_turn(r, &t, verb, |r| cartridge::run(r, &t, ns))
        }
        "cartridge" => cartridge::run(r, &t, ns),
        "page" => page::run(r, &t, ns),
        "constellation" => constellation::run(r, &t, ns),
        "history" => reports::history(r, &t, ns),
        "scan-report" => reports::scan(r, &t, ns),
        "station" | "register" => {
            turn::with_turn(r, &t, verb, |r| registration::run(r, &t, verb, ns))
        }
        "palette" if ns["action"] == "fit" => {
            turn::with_turn(r, &t, verb, |r| palette::run(r, &t, ns))
        }
        "palette" => palette::run(r, &t, ns),
        "cancel" => r.exec(&t, &t.shell(&t.in_env(&format!("exec {CLIENT} cancel")), false)),
        "decide" => {
            let command = format!(
                "exec {CLIENT} decide {}",
                shell_quote(&token(&ns["decision"]))
            );
            r.exec(&t, &t.shell(&t.in_env(&command), false))
        }
        "replay" => {
            let command = format!(
                "exec python3 {}/repo/ros/tatbot_bringup/scripts/replay_run.py {} --rate {}{}",
                t.root,
                shell_quote(&token(&ns["run_id"])),
                token(&ns["rate"]),
                if ns["no_viewer"] == true {
                    " --no-viewer"
                } else {
                    ""
                }
            );
            r.exec(&t, &t.shell(&t.in_env(&command), false))
        }
        "chain" => {
            let runs = ns["runs"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|run| shell_quote(&token(run)))
                .collect::<Vec<_>>()
                .join(" ");
            let cmd = t.in_env(&format!("exec ros2 run tatbot_calib chain {runs}"));
            let text = r.step("chain", &t.shell(&cmd, false), None, false)?;
            let ok = text
                .lines()
                .rev()
                .find(|line| line.starts_with("{\"ok\""))
                .and_then(|line| serde_json::from_str::<Value>(line).ok())
                .and_then(|doc| doc["ok"].as_bool());
            Ok(i32::from(!ok.unwrap_or(r.ctx.dry_run)))
        }
        _ => Err((
            EXIT_TOOL_FAILED,
            format!("unsupported native ROS verb {verb}"),
        )),
    }
}

fn ros_logs(r: &mut Runner, ns: &Value) -> Result<i32> {
    let workflow = token(&ns["workflow"]);
    let what = token(&ns["what"]);
    let mut args = vec![what.clone()];
    if matches!(what.as_str(), "show" | "tail") {
        let id = ns["run_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| (crate::EXIT_USAGE, format!("logs {what} needs a run id")))?;
        if what == "tail" {
            args.push("-f".into())
        }
        args.push(id.into());
    } else {
        args.push(workflow.clone())
    }
    let owner = (workflow != "ros-cli")
        .then(|| Target::resolve(r.ctx))
        .transpose()?;
    let node = owner.as_ref().map_or("local", |t| t.node.as_str());
    let lane = owner.as_ref().and_then(|t| {
        t.lane
            .map(|_| format!("{}/logs", t.root_arg.trim_end_matches('/')))
    });
    let label = lane
        .as_ref()
        .map_or_else(|| node.to_owned(), |dir| format!("{node} {dir}"));
    r.say(&format!(
        "[{label}] tatbot logs {}",
        crate::shell_join(&args)
    ));
    if r.ctx.dry_run {
        return Ok(0);
    }
    if owner.as_ref().is_some_and(|t| t.ssh.is_some()) {
        let (code, text) = crate::logs::read_remote(
            &crate::nodes::load_nodes(&r.ctx.repo),
            node,
            &args,
            lane.as_deref(),
        );
        if code == 255 {
            return Err((
                crate::EXIT_HW_UNREACHABLE,
                format!("{node}: log read failed: {}", text.trim()),
            ));
        }
        if !text.is_empty() {
            let sink = if code == 0 { &mut r.out } else { &mut r.err };
            let _ = writeln!(sink, "{}", text.trim_end());
        }
        return Ok(code);
    }
    if let Some(root) = lane {
        // A local lane shares its log directory with the host. Scope its
        // override to the child, never the calling process or another lane.
        args.insert(0, "logs".into());
        let mut cmd = session::cli(r, &args)?;
        cmd.env("TATBOT_LOG_LOCAL", "1")
            .env("TATBOT_LOG_ROOT", root);
        return (r.launch)(&mut cmd)
            .map(|status| status.code().unwrap_or(EXIT_TOOL_FAILED))
            .map_err(|e| (EXIT_TOOL_FAILED, e.to_string()));
    }
    Ok(crate::logs::exec_logs(r.ctx, &args, &[], r.out, r.err))
}
