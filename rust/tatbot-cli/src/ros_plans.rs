//! Turn a parsed ROS command into validated arguments for preview, execution,
//! and `ros-cli` run logging. All ROS commands run through `crate::ros_runtime`.
use serde_json::Value;

use crate::registry::{Plan, Verb};
use crate::{Ctx, EXIT_USAGE, options};

pub(crate) fn plan(
    ctx: &Ctx,
    verb: &Verb,
    args: &[String],
    passthrough: &[String],
) -> Result<Plan, (i32, String)> {
    let ns = options::parse(verb, args)?;
    if verb.verb == "draw" {
        for name in ["speed", "at", "width", "site", "constellation"] {
            if ns[name].as_str().is_some_and(|s| s.trim().is_empty()) {
                return Err((
                    EXIT_USAGE,
                    format!("tatbot ros draw: --{name}: a nonblank value is required"),
                ));
            }
        }
    }
    if !passthrough.is_empty() {
        return Err((
            EXIT_USAGE,
            format!(
                "tatbot {}: this command has no passthrough arguments",
                verb.full_name()
            ),
        ));
    }
    let _ = worker_args(ctx, verb.verb, &ns)?;
    crate::ros_runtime::plan(ctx, verb, &ns)?.ok_or_else(|| {
        (
            EXIT_USAGE,
            format!("unsupported ROS command: {}", verb.full_name()),
        )
    })
}

pub(crate) fn worker_args(ctx: &Ctx, verb: &str, ns: &Value) -> Result<Vec<String>, (i32, String)> {
    let mut cmd = Worker::new(verb, ns, ctx);
    cmd.build(verb)?;
    Ok(cmd.argv)
}

pub(crate) fn is_readonly_draw(repo: &std::path::Path, verb: &Verb, verb_args: &[String]) -> bool {
    if (verb.noun, verb.verb) != ("ros", "draw") {
        return false;
    }
    let Ok(ns) = options::parse_at(repo, verb, verb_args) else {
        return false;
    };
    (ns["progress"] == true || !ns["wait"].is_null()) && ns["program"].is_null()
}

pub(crate) fn is_readonly_setup(repo: &std::path::Path, verb: &Verb, verb_args: &[String]) -> bool {
    if (verb.noun, verb.verb) != ("ros", "setup") {
        return false;
    }
    let Ok(ns) = options::parse_at(repo, verb, verb_args) else {
        return false;
    };
    ns["progress"] == true || !ns["wait"].is_null() || ns["due"] == true
}

// Refine only the advertised effects, leaving the tier and all gates intact.
pub(crate) fn refine_effects(ctx: &Ctx, verb: &Verb, effects: &mut Vec<String>) {
    if !matches!(
        verb.verb,
        "cartridge" | "register" | "inspect" | "setup" | "draw"
    ) {
        return;
    }
    let Some(args) = ctx.invocation.command_tokens.get(2..) else {
        return;
    };
    let Ok(ns) = options::parse(verb, args) else {
        return;
    };
    let read = ns["progress"] == true || !ns["wait"].is_null();
    let omit: &[&str] = match verb.verb {
        "cartridge" if ns["action"] == "fit" => &["sensor_read"],
        "cartridge" if ns["action"] == "observe" => {
            &["remote_write", "stop_process", "autonomous_motion"]
        }
        "cartridge" => &[
            "remote_write",
            "stop_process",
            "autonomous_motion",
            "sensor_read",
        ],
        "register" if ns["plan_only"] == true => &["autonomous_motion", "sensor_read"],
        "inspect" if ns["depth_only"] == true => &["autonomous_motion"],
        "setup" if read || ns["due"] == true => &[
            "autonomous_motion",
            "remote_write",
            "sensor_read",
            "write_files",
            "start_process",
            "stop_process",
        ],
        "setup" if matches!(ns["hardware"].as_str(), Some("mock" | "fake")) => {
            &["autonomous_motion"]
        }
        "draw" if read && ns["program"].is_null() => &["autonomous_motion", "write_files"],
        _ => &[],
    };
    effects.retain(|effect| !omit.contains(&effect.as_str()));
}

// The worker uses argparse. Preserve float tokens, including the sign and minimum
// two digits on exponents. Coordinate lists must use plain negative decimals
// because argparse reads a detached '-1e-6' operand as a new option.
fn exponent(mantissa: &str, exp: i32) -> String {
    format!("{mantissa}e{exp:+03}")
}

pub(crate) fn token(value: &Value) -> String {
    if let Some(s) = value.as_str() {
        return s.to_owned();
    }
    if value.is_f64() {
        let text = format!("{:?}", value.as_f64().unwrap());
        if let Some((mantissa, exp)) = text.split_once('e') {
            return exponent(mantissa, exp.parse().unwrap());
        }
        return text;
    }
    value.to_string()
}

pub(crate) fn coordinate(value: &Value) -> String {
    if let Some(n) = value.as_f64()
        && n < 0.0
        && (n.abs() < 1e-4 || n.abs() >= 1e16)
    {
        return n.to_string();
    }
    token(value)
}

// Python's :g format used by the ROS worker has six significant digits.
// Decide between decimal and scientific notation *after* rounding.
pub(crate) fn general(n: f64) -> String {
    let sci = format!("{n:.5e}");
    let Some((mantissa, power)) = sci.split_once('e') else {
        return sci;
    };
    let exp: i32 = power.parse().unwrap();
    let trim = |s: &str| s.trim_end_matches('0').trim_end_matches('.').to_owned();
    if !(-4..6).contains(&exp) {
        return exponent(&trim(mantissa), exp);
    }
    if exp == 5 {
        return format!("{n:.0}");
    }
    trim(&format!("{n:.precision$}", precision = (5 - exp) as usize))
}

struct Worker<'a> {
    argv: Vec<String>,
    ns: &'a Value,
    ctx: &'a Ctx,
}

impl<'a> Worker<'a> {
    fn new(name: &str, ns: &'a Value, ctx: &'a Ctx) -> Self {
        Self {
            argv: vec![name.to_owned()],
            ns,
            ctx,
        }
    }

    fn build(&mut self, name: &str) -> Result<(), (i32, String)> {
        match name {
            "cartridge" => {
                self.positional("action");
                self.positional_if_set("tool");
                self.nonempty(&["instance"]);
                self.json();
            }
            "constellation" => {
                self.positional("action");
                self.nonempty(&["site"]);
                self.general("seconds", false);
                if self.ns["action"] == "patch" {
                    self.general("width_mm", false);
                    self.general("height_mm", false);
                }
                self.nonempty(&["drop"]);
                self.flags(&["fresh"]);
                self.json();
            }
            "palette" => {
                self.positional("action");
                self.positional("caps");
                self.repeat("level_mm");
            }
            "deploy" => self.flags(&["no_build", "units", "clean"]),
            "up" => self.flags(&[
                "hardware",
                "config",
                "estop",
                "relay_addr",
                "page",
                "no_touch",
                "rerun",
                "hold",
                "probe",
                "no_wait",
            ]),
            "down" => self.flags(&["router", "hold"]),
            "status" => self.json(),
            "page" => {
                self.flags(&["seconds"]);
                self.json();
            }
            "station" => self.nonempty(&["against"]),
            "register" => self.register(),
            "setup" => self.setup(),
            "chain" => self.positional("runs"),
            "calib" => self.calib(),
            "draw" => self.draw(),
            "touch" => {
                self.coordinates(&["start", "rpy", "direction"]);
                self.flags(&["prior", "speed", "max_travel", "probe", "move"]);
            }
            "inspect" => self.flags(&[
                "run",
                "photo",
                "frames",
                "poses",
                "depth_only",
                "closeup",
                "no_closeup",
            ]),
            "views" => self.views(),
            "decide" => self.positional("decision"),
            "cancel" => {}
            "turn" => {
                self.positional("action");
                self.positional_if_set("why");
                self.general("minutes", false);
                if self.ns["holder"] != "" {
                    self.flag("holder", "--as");
                }
                self.flags(&["over"]);
                self.json();
            }
            "logs" => {
                self.positional("what");
                self.positional_if_set("run_id");
                self.flags(&["workflow"]);
            }
            "replay" => {
                self.positional("run_id");
                self.argv
                    .extend(["--rate".into(), coordinate(&self.ns["rate"])]);
                self.flags(&["no_viewer"]);
            }
            "history" => {
                self.nonempty(&["type"]);
                self.flags(&["kept"]);
                self.json();
            }
            "scan-report" if self.ns["list"] == true => self.flags(&["list"]),
            "scan-report" => {
                self.positional_if_set("run_id");
                self.flags(&["surface_now", "fetch", "no_fetch"]);
            }
            "relay-install" => {
                self.repeat("dest");
                self.flags(&["bind", "probe", "machine", "keys"]);
            }
            "supply" => {
                self.positional("action");
                self.flags(&["volts", "amps", "hz", "seconds", "dwell"]);
                self.json();
            }
            _ => return Err((EXIT_USAGE, format!("unsupported ROS worker command {name}"))),
        }
        Ok(())
    }

    fn register(&mut self) {
        self.tool();
        self.joined(&["table_z", "spread"]);
        if self.ns["max_holds"] != 0 {
            self.flags(&["max_holds"]);
        }
        self.nonempty(&["prior"]);
        self.flags(&["holds"]);
        self.coordinates(&["center", "heights"]);
        self.flags(&[
            "palette_offsets_mm",
            "palette_heights_mm",
            "inclination_test",
            "palette_headings",
            "wrist_only",
            "find",
            "verify",
            "approach_test",
            "adopt",
            "plan_only",
        ]);
    }

    fn calib(&mut self) {
        self.positional("action");
        self.tool();
        self.nonempty(&["run", "tile", "camera"]);
        self.joined_nonempty(&["attitudes", "heading_deg"]);
        self.flags(&[
            "station_only",
            "across_only",
            "derive_gauges",
            "adopt",
            "force",
        ]);
        self.nonempty(&["palette_probe"]);
        self.flags(&["ball_reference", "mount_only", "convex_tilts"]);
    }

    fn setup(&mut self) {
        if self.poll() {
            return;
        }
        self.tool();
        self.flags(&[
            "hardware",
            "estop",
            "relay_addr",
            "tile",
            "rig_only",
            "cartridge_only",
            "prior",
            "rerun",
            "verify",
        ]);
        self.flag("start", "--from");
        self.general("heading_deg", true);
        self.flags(&["only", "detach"]);
    }

    fn draw(&mut self) {
        if self.poll() {
            return;
        }
        self.positional_if_set("program");
        self.flags(&["detach"]);
        self.tool();
        self.flags(&[
            "from_op",
            "resume",
            "inspect",
            "no_inspect",
            "hold",
            "no_wake",
            "speed",
            "rehearse",
            "dry_dips",
            "real_dips",
        ]);
        self.joined(&["standoff_mm", "trim_mm"]);
        self.flags(&["depth_hold", "rinse_first"]);
        self.joined_nonempty(&["ends", "pace", "works_on", "at", "width"]);
        self.nonempty(&["site", "constellation"]);
    }

    fn poll(&mut self) -> bool {
        let token = if self.ns["progress"] == true {
            "--progress".to_owned()
        } else if self.ns["due"] == true {
            "--due".to_owned()
        } else if let Some(seconds) = self.ns["wait"].as_str() {
            if seconds.is_empty() {
                "--wait".to_owned()
            } else {
                format!("--wait={seconds}")
            }
        } else {
            return false;
        };
        self.argv.push(token);
        self.json();
        true
    }

    fn views(&mut self) {
        self.flags(&[
            "label",
            "run",
            "frames",
            "fetch",
            "overhead",
            "depth",
        ]);
        self.joined_nonempty(&["points"]);
        for (keep, flag) in [
            ("land", "--hold"),
            ("wake", "--no-wake"),
            ("wrist", "--no-wrist"),
        ] {
            if self.ns[keep] == false {
                self.argv.push(flag.to_owned());
            }
        }
        self.general("hover_mm", true);
    }

    fn json(&mut self) {
        if self.ctx.json {
            self.argv.push("--json".into());
        }
    }

    fn tool(&mut self) {
        // The arm owner resolves its own fitted tool. Only an explicit selection
        // (including one supplied by the environment) crosses this boundary.
        if self.ctx.tool_source.as_deref() != Some("configured")
            && let Some(tool) = &self.ctx.ee_tool
        {
            self.argv.extend(["--ee-tool".into(), tool.clone()]);
        }
    }

    fn positional(&mut self, key: &str) {
        match &self.ns[key] {
            Value::Null => {}
            Value::Array(values) => self.argv.extend(values.iter().map(token)),
            value => self.argv.push(token(value)),
        }
    }

    fn positional_if_set(&mut self, key: &str) {
        if self.ns[key] != "" {
            self.positional(key);
        }
    }

    fn option(key: &str) -> String {
        format!("--{}", key.replace('_', "-"))
    }

    fn flag(&mut self, key: &str, flag: &str) {
        match &self.ns[key] {
            Value::Null | Value::Bool(false) => {}
            Value::Bool(true) => self.argv.push(flag.into()),
            Value::Array(values) if values.is_empty() => {}
            _ => {
                self.argv.push(flag.into());
                self.positional(key);
            }
        }
    }

    fn flags(&mut self, keys: &[&str]) {
        for key in keys {
            self.flag(key, &Self::option(key));
        }
    }

    fn nonempty(&mut self, keys: &[&str]) {
        for key in keys {
            if self.ns[key] != "" {
                self.flag(key, &Self::option(key));
            }
        }
    }

    fn repeat(&mut self, key: &str) {
        if let Some(values) = self.ns[key].as_array() {
            for value in values {
                self.argv.extend([Self::option(key), token(value)]);
            }
        }
    }

    fn coordinates(&mut self, keys: &[&str]) {
        for key in keys {
            if let Some(values) = self.ns[key].as_array()
                && !values.is_empty()
            {
                self.argv.push(Self::option(key));
                self.argv.extend(values.iter().map(coordinate));
            }
        }
    }

    fn joined(&mut self, keys: &[&str]) {
        for key in keys {
            if !self.ns[key].is_null() {
                self.argv
                    .push(format!("{}={}", Self::option(key), token(&self.ns[key])));
            }
        }
    }

    fn joined_nonempty(&mut self, keys: &[&str]) {
        for key in keys {
            if self.ns[key] != "" {
                self.joined(&[key]);
            }
        }
    }

    fn general(&mut self, key: &str, join: bool) {
        if let Some(n) = self.ns[key].as_f64() {
            if join {
                self.argv
                    .push(format!("{}={}", Self::option(key), general(n)));
            } else {
                self.argv.extend([Self::option(key), general(n)]);
            }
        }
    }
}
