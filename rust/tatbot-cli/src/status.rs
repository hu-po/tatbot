//! Single-deadline status collection. Required unknowns make the report
//! incomplete, while observed failures and advisory unknowns stay visible.
mod fleet;
mod gpu;
mod probes;
mod resources;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output};
use std::time::{Duration, Instant};

use chrono::Utc;
use serde_json::{Map, Value, json};

use crate::gates;
use crate::logs;
use crate::nodes::{self, NodeMap};
use crate::profiles;
use crate::{Ctx, EXIT_OK, EXIT_TOOL_FAILED, emit_error, json_pretty};

fn git_observation(repo: &Path, deadline: Deadline) -> Result<Value, String> {
    if !repo.join(".git").exists() {
        let receipt_path = repo.join(".tatbot-deploy.json");
        let text = fs::read_to_string(&receipt_path).map_err(|_| {
            format!(
                "no Git checkout or deployment receipt at {}",
                repo.display()
            )
        })?;
        let doc: Value =
            serde_json::from_str(&text).map_err(|e| format!("invalid deployment receipt: {e}"))?;
        let sha = doc
            .get("source_commit")
            .and_then(Value::as_str)
            .filter(|s| {
                s.len() == 40
                    && s.chars()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
            })
            .ok_or_else(|| "deployment manifest has invalid source_commit".to_string())?;
        return Ok(json!({
            "sha": &sha[..7],
            "dirty": Value::Null,
            "source": "deployment_manifest",
            "source_commit": sha,
            "content_verified": false,
        }));
    }
    let git = |args: &[&str]| deadline.text(Command::new("git").args(args).current_dir(repo));
    let sha = git(&["rev-parse", "--short", "HEAD"])?;
    let changes = git(&["status", "--porcelain", "--untracked-files=no"])?;
    Ok(json!({"sha":sha.trim(),"dirty":!changes.trim().is_empty()}))
}

const SCHEMA: &str = "tatbot.status/2";
type Probe = Result<Value, String>;
fn now() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}
fn elapsed(start: Instant) -> f64 {
    (start.elapsed().as_secs_f64() * 1000.).round() / 1000.
}

#[derive(Clone, Copy)]
pub(crate) struct Deadline(Instant);

impl Deadline {
    fn new(seconds: f64) -> Self {
        Self(Instant::now() + Duration::from_secs_f64(seconds))
    }
    pub(crate) fn cap(self, seconds: f64) -> Self {
        Self(self.0.min(Self::new(seconds).0))
    }
    pub(crate) fn remaining(self) -> Result<Duration, String> {
        let left = self.0.saturating_duration_since(Instant::now());
        if left.is_zero() {
            Err("collection deadline expired".into())
        } else {
            Ok(left)
        }
    }
    // The timeout utility terminates the process group, including subprocesses
    // still holding an output pipe open. Never round a positive deadline to zero.
    fn output(self, cmd: &Command) -> Result<Output, String> {
        let mut timed = Command::new("timeout");
        timed
            .args([
                "--kill-after=0.25",
                "--",
                &self.remaining()?.as_secs_f64().to_string(),
            ])
            .arg(cmd.get_program())
            .args(cmd.get_args());
        if let Some(dir) = cmd.get_current_dir() {
            timed.current_dir(dir);
        }
        for (key, val) in cmd.get_envs() {
            if let Some(value) = val {
                timed.env(key, value);
            } else {
                timed.env_remove(key);
            }
        }
        timed.output().map_err(|e| e.to_string())
    }
    pub(crate) fn text(self, cmd: &Command) -> Result<String, String> {
        let reply = self.output(cmd)?;
        if !reply.status.success() {
            return Err(failure(&cmd.get_program().to_string_lossy(), &reply));
        }
        String::from_utf8(reply.stdout).map_err(|e| e.to_string())
    }
}

fn failure(name: &str, reply: &Output) -> String {
    let detail = if reply.stderr.is_empty() {
        &reply.stdout
    } else {
        &reply.stderr
    };
    format!(
        "{name} exit {}: {}",
        reply.status.code().unwrap_or(-1),
        String::from_utf8_lossy(detail)
            .trim()
            .chars()
            .take(300)
            .collect::<String>()
    )
}

struct Observations<'a> {
    ctx: &'a Ctx,
    rows: Map<String, Value>,
    roles: Vec<String>,
    deadline: Deadline,
}
impl Observations<'_> {
    fn owns(&self, role: &str) -> bool {
        self.roles.iter().any(|r| r == role)
    }
    fn record(
        &mut self,
        name: &str,
        status: &str,
        value: Value,
        reason: Option<&str>,
        required: bool,
    ) {
        let node = &self.ctx.node;
        self.rows.insert(name.into(),json!({"node":node,"vantage_node":node,"checked_at":now(),"status":status,"value":value,"reason":reason,"required":required}));
    }
    fn skip(&mut self, name: &str, reason: Option<&str>) {
        self.record(
            name,
            "not_applicable",
            Value::Null,
            reason.or(Some("not owned by this node's configured roles")),
            false,
        );
    }
    fn result(&mut self, name: &str, required: bool, reason: Option<&str>, value: Probe) {
        match value {
            Ok(v) => self.record(
                name,
                if v == false { "failed" } else { "ok" },
                v,
                reason,
                required,
            ),
            Err(e) => self.record(name, "unknown", Value::Null, Some(&e), required),
        }
    }
    fn probe(
        &mut self,
        name: &str,
        required: bool,
        reason: Option<&str>,
        f: impl FnOnce() -> Probe,
    ) {
        self.result(
            name,
            required,
            reason,
            self.deadline.remaining().and_then(|_| f()),
        )
    }
    fn ros(&mut self, map: &NodeMap, driver: &Value) {
        let d = self.deadline;
        if self.owns("ros") {
            self.probe("arms.xarm", true, None, || {
                probes::ping(
                    driver["xarm_ip"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .ok_or("controller address not configured")?,
                    d,
                )
            });
        } else {
            self.skip("arms.xarm", None);
        }
        if self.owns("estop") {
            self.probe("estop_device", true, None, || {
                probes::estop(
                    driver["estop_device"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .ok_or("device path not configured")?,
                    map,
                    d,
                )
            });
        } else {
            self.skip("estop_device", None);
        }
        let reason = "not probed: ping does not establish driver readiness; status never opens an arm connection";
        if !self.owns("ros") {
            self.skip("estop_heartbeat", None);
            self.skip("rig_turn", None);
            self.skip("arm_connection_ready", Some(reason));
            return;
        }
        self.record(
            "arm_connection_ready",
            "unknown",
            Value::Null,
            Some(reason),
            false,
        );
        let report = d
            .remaining()
            .and_then(|_| crate::ros_runtime::read_local(&self.ctx.repo, &self.ctx.node, d));
        self.result(
            "rig_turn",
            false,
            Some("whose the rig is (tatbot ros turn): null when no session holds it"),
            report
                .as_ref()
                .map(|r| r["turn"].clone())
                .map_err(|e| format!("no workspace answered ({e})")),
        );
        match report
            .as_ref()
            .map_err(Clone::clone)
            .and_then(probes::heartbeat)
        {
            Ok((state, value, reason)) => {
                self.record("estop_heartbeat", state, value, reason.as_deref(), false)
            }
            Err(e) => self.record(
                "estop_heartbeat",
                "unknown",
                Value::Null,
                Some(&format!("no stack: e-stop unknown ({e})")),
                false,
            ),
        }
    }

    fn records(&mut self) {
        let ctx = self.ctx;
        let repo = &ctx.repo;
        let reason = "config/workspace.yaml record (overlaid by fitted-cartridge record on a ROS owner), not physical tool verification";
        self.probe("fitted_tool_last_touchoff", true, Some(reason), || {
            match gates::read_workspace_tools(repo)? {
                Some(map) if map.is_empty() => Err("no tool_id in config/workspace.yaml".into()),
                value => Ok(json!(value)),
            }
        });
        self.probe("runs_running", true, None, || {
            logs::running_runs(&logs::log_root(repo), &ctx.node).map_err(|e| e.to_string())
        });
        #[cfg(not(tatbot_private_nouns))]
        self.skip(
            "unlanded_work",
            Some("worktree inventory is unavailable in this checkout"),
        );
        #[cfg(tatbot_private_nouns)]
        if repo.join(".git").exists() {
            let reason =
                "worktrees with uncommitted or unpushed-to-main changes (tatbot work status)";
            let deadline = self.deadline;
            self.probe("unlanded_work", false, Some(reason), || {
                let v = crate::work::summary(repo, &ctx.node, Some(deadline))?;
                Ok(json!({
                    "unlanded":v["unlanded"], "parked":v["parked"],
                    "stale_remote":v["stale_remote"],
                    "oldest_unlanded_hours":v["oldest_unlanded_hours"],
                    "mirror_clean":v["mirror"]["clean"],
                }))
            });
        } else {
            self.skip(
                "unlanded_work",
                Some("this installation has no Git checkout"),
            );
        }
        let reason = "the `tatbot rig sleep` marker on this node; absent means never slept here";
        self.probe("rig_power", false, Some(reason), || {
            Ok(gates::read_rig_state()?
                .map(|st| {
                    json!({
                        "state":st.state,"since":st.since,"by":st.by,
                        "run_id":st.run_id,"nodes":st.nodes,
                    })
                })
                .unwrap_or_default())
        });
        if self.rows["rig_power"]["value"]["state"] == "asleep" {
            self.rows["rig_power"]["status"] = json!("failed");
            self.rows["rig_power"]["reason"] =
                json!("asleep: hardware verbs refuse until `tatbot rig wake`");
        }
    }
    fn services(&mut self, map: &NodeMap, options: &Value) {
        let d = self.deadline;
        let ctx = self.ctx;
        let path = ctx.repo.join("config/lights.json");
        if !path.is_file() {
            self.skip("lights", Some("no config/lights.json in this checkout"));
        } else {
            let reason = "the light service's account of each lamp with rules this node drives; lighting only, never a gate";
            match d
                .remaining()
                .and_then(|_| probes::lights(&path, &self.roles, d))
            {
                Ok(None) => self.skip(
                    "lights",
                    Some("config/lights.json gives this node's roles no lamp with rules"),
                ),
                Ok(Some(v)) => self.record("lights", "ok", v, Some(reason), false),
                Err(e) => self.result("lights", false, None, Err(e)),
            }
        }
        if let Some(gpu) = map
            .get(&ctx.node)
            .and_then(|r| r.raw.get("gpu"))
            .filter(|v| !v.is_null())
        {
            self.probe(
                "gpu_lease",
                true,
                Some("slot holders, waiters and free memory; a GPU job takes its own slot"),
                || gpu::observe(gpu, d),
            );
        } else {
            self.skip(
                "gpu_lease",
                Some("no `gpu` record for this node in config/nodes.json: no GPU lease"),
            );
        }
        let reason =
            Some("the generator is started on demand and stops itself when idle; absent is normal");
        if self.owns("inkgen") {
            self.probe("inkgen", true, reason, || probes::inkgen(d))
        } else {
            self.skip("inkgen", reason);
        }
        if options["no_service_discovery"] != true {
            self.probe("fleet_services", false, None, || {
                fleet::service_discovery(ctx, map, d)
            });
        }
        if options["cams"] == true
            && let Some(cameras) = nodes::load_document(&ctx.repo)["__cameras__"].as_object()
        {
            for (name, ip) in cameras {
                let key = format!("cameras.{name}");
                if self.owns("cameras-lan") {
                    self.probe(&key, true, None, || {
                        probes::ping(ip.as_str().ok_or("invalid camera address")?, d)
                    });
                } else {
                    self.skip(&key, None);
                }
            }
        }
    }
}

fn collect(ctx: &Ctx, map: &NodeMap, options: &Value, timeout: f64) -> Value {
    let started = Instant::now();
    let d = Deadline::new(timeout);
    let mut obs = Observations {
        ctx,
        rows: Map::new(),
        roles: nodes::roles_of(map, &ctx.node),
        deadline: d,
    };
    let profile = d
        .remaining()
        .and_then(|_| profiles::load_profile(&ctx.repo, None));
    obs.result(
        "profile",
        true,
        None,
        profile
            .as_ref()
            .map(|p| json!(p.name))
            .map_err(Clone::clone),
    );
    obs.probe("repo", true, None, || git_observation(&ctx.repo, d));
    obs.probe("host_resources", false, None, || {
        resources::resources(&ctx.repo, d)
    });
    obs.probe("systemd_services", false, None, || {
        Ok(resources::systemd(d))
    });
    obs.ros(
        map,
        profile
            .as_ref()
            .map(|p| &p.raw["driver"])
            .unwrap_or(&Value::Null),
    );
    obs.records();
    obs.services(map, options);
    let complete = !obs
        .rows
        .values()
        .any(|row| row["status"] == "unknown" && row["required"] == true);
    json!({"schema":SCHEMA,"schema_version":2,"scope":"local","node":ctx.node,"vantage_node":ctx.node,"roles":obs.roles,"checked_at":now(),"complete":complete,"elapsed_s":elapsed(started),"observations":obs.rows})
}

fn legacy(report: &Value) -> Value {
    if let Some(nodes) = report["nodes"].as_object() {
        let results: Map<_, _> = nodes
            .iter()
            .map(|(name, r)| {
                (
                    name.clone(),
                    if r["scope"] == "local" {
                        legacy(r)
                    } else {
                        r.clone()
                    },
                )
            })
            .collect();
        return json!({"scope":"fleet","node":report["node"],"complete":report["complete"],"nodes":results});
    }
    let mut v =
        json!({"node":report["node"],"roles":report["roles"],"checked_at":report["checked_at"]});
    for (name, row) in report["observations"].as_object().unwrap() {
        if matches!(name.as_str(), "estop_heartbeat" | "arm_connection_ready") {
            continue;
        }
        if let Some((group, key)) = name.split_once('.') {
            if !v[group].is_object() {
                v[group] = json!({});
            }
            v[group][key] = row["value"].clone();
        } else {
            v[name] = row["value"].clone();
        }
    }
    v
}

fn render(report: &Value, prefix: &str, out: &mut dyn Write) {
    let show = |v: &Value| v.as_str().unwrap_or("").to_owned();
    let _ = writeln!(
        out,
        "{prefix}tatbot status — {} from {}  {}",
        show(&report["scope"]),
        show(&report["vantage_node"]),
        show(&report["checked_at"])
    );
    let indent = format!("{prefix}  ");
    let services;
    let rows = if let Some(nodes) = report["nodes"].as_object() {
        for (node, row) in nodes {
            if row["scope"] == "local" {
                render(row, &indent, out);
            } else {
                let _ = writeln!(
                    out,
                    "{indent}{node}: {} — {}",
                    show(&row["status"]),
                    show(&row["reason"])
                );
            }
        }
        services = json!({"fleet_services":report["fleet_services"]});
        &services
    } else {
        &report["observations"]
    };
    for (name, row) in rows.as_object().unwrap() {
        let _ = writeln!(
            out,
            "{indent}{name:<28} {:<14} {}",
            show(&row["status"]),
            row["value"]
        );
        if let Some(reason) = row["reason"].as_str() {
            let _ = writeln!(out, "{indent}  {reason}");
        }
    }
    let _ = writeln!(
        out,
        "{indent}collection {}",
        if report["complete"] == true {
            "complete"
        } else {
            "incomplete (see unknown observations)"
        }
    );
}

pub fn exec_status(
    ctx: &Ctx,
    verb: &crate::registry::Verb,
    args: &[String],
    map: &NodeMap,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> i32 {
    let options = match crate::options::parse(verb, args) {
        Ok(v) => v,
        Err((code, msg)) => return emit_error(ctx.json, code, Some("args"), &msg, None, err),
    };
    let timeout = options["timeout_s"].as_f64().unwrap_or(15.);
    let report = if options["fleet"] == true {
        fleet::collect(ctx, map, options["cams"] == true, timeout)
    } else {
        collect(ctx, map, &options, timeout)
    };
    let complete = report["complete"] == true;
    if ctx.json {
        let payload = if options["schema_version"] == 1 {
            legacy(&report)
        } else {
            report
        };
        let _ = writeln!(out, "{}", json_pretty(&payload));
    } else {
        render(&report, "", out);
    }
    if complete { EXIT_OK } else { EXIT_TOOL_FAILED }
}
