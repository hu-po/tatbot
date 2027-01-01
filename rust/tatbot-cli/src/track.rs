//! Rust tracker catalogue and offline source comparison matching
//! `scripts/lib/tracker_catalogue.py` and `scripts/lib/tatbot_cli/verbs/track.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::Path;

use serde::Serialize;
use serde_json::Value;

use crate::{Ctx, EXIT_OK, EXIT_TOOL_FAILED, EXIT_USAGE, emit_error};

const SCHEMA_VERSION: i64 = 1;
const CONTACTS: &[&str] = &["hover", "ink", "probe"];
const MODES: &[&str] = &["off", "shadow", "fused"];
const MEASURES: &[&str] = &[
    "print_pose",
    "print_motion",
    "skin_motion",
    "limb_pose",
    "head_pose",
];
const REFERENCES: &[&str] = &["absolute", "since_setup", "between_frames"];
const SENSORS: &[&str] = &["wrist", "overhead"];
const STATUSES: &[&str] = &["fused", "published", "replayed"];
const COUNTS: &[&str] = &["markers", "matches", "landmarks"];
const EVIDENCE: &[&str] = &["rig", "replay", "sim"];
const TRACKER_KEYS: &[&str] = &[
    "display_name",
    "measures",
    "reference",
    "sensor",
    "status",
    "error",
    "filter",
    "measured_on",
    "wrong_when",
    "gate",
    "cost",
];
const ERROR_KEYS: &[&str] = &["sigma_m", "median_m", "per", "min_count", "far"];
const CONTEXT_FIELDS: &[&str] = &["surface", "site", "contact", "tool"];

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TrackStatusArgs {
    pub surface: Option<String>,
    pub site: Option<String>,
    pub contact: Option<String>,
    pub tool: Option<String>,
    pub sim: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Context {
    pub surface: String,
    pub site: String,
    pub contact: String,
    pub tool: Option<String>,
}

impl Context {
    fn get_field(&self, key: &str) -> Option<&str> {
        match key {
            "surface" => Some(self.surface.as_str()),
            "site" => Some(self.site.as_str()),
            "contact" => Some(self.contact.as_str()),
            "tool" => self.tool.as_deref(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct Tracker {
    measures: String,
    status: String,
    measured_on: Vec<Context>,
    evidence_in: BTreeMap<Context, String>,
}

impl Tracker {
    fn evidence_for(&self, context: &Context) -> Option<&str> {
        if let Some(ev) = self.evidence_in.get(context) {
            return Some(ev.as_str());
        }
        let generic = Context {
            tool: None,
            ..context.clone()
        };
        self.evidence_in.get(&generic).map(String::as_str)
    }
}

#[derive(Debug, Clone)]
struct Rule {
    name: String,
    match_fields: BTreeMap<String, Option<String>>,
    modes: BTreeMap<String, String>,
}

impl Rule {
    fn matches(&self, context: &Context) -> bool {
        self.match_fields
            .iter()
            .all(|(k, expected)| context.get_field(k) == expected.as_deref())
    }
}

struct Profiles {
    rules: Vec<Rule>,
    trackers: BTreeMap<String, Tracker>,
    file_name: String,
    simulator: bool,
}

impl Profiles {
    fn can_fuse_baseline(&self, tracker: &Tracker, context: &Context) -> bool {
        if tracker.status != "fused" {
            return false;
        }
        let admissible: Vec<&Context> = tracker
            .evidence_in
            .iter()
            .filter(|(_, ev)| self.simulator || ev.as_str() != "sim")
            .map(|(c, _)| c)
            .collect();
        admissible.iter().any(|c| c.surface == context.surface)
            && admissible.iter().any(|c| c.contact == context.contact)
    }

    fn require_fusion_evidence(
        &self,
        rule: &Rule,
        name: &str,
        context: &Context,
    ) -> Result<(), String> {
        let tracker = &self.trackers[name];
        match tracker.evidence_in.get(context) {
            None => {
                if !self.can_fuse_baseline(tracker, context) {
                    return Err(format!(
                        "{}: {}: {name} has no measurement for {context:?}",
                        self.file_name, rule.name
                    ));
                }
                Ok(())
            }
            Some(ev) if ev == "sim" && !self.simulator => Err(format!(
                "{}: {}: {name} has only sim evidence for {context:?}",
                self.file_name, rule.name
            )),
            Some(_) => Ok(()),
        }
    }

    fn resolve(&self, context: &Context) -> Result<(BTreeMap<String, String>, usize), String> {
        let Some((idx, rule)) = self
            .rules
            .iter()
            .enumerate()
            .find(|(_, r)| r.matches(context))
        else {
            return Err(format!(
                "{}: no rule matches {context:?}",
                self.file_name
            ));
        };
        for (name, mode) in &rule.modes {
            if mode == "fused" {
                self.require_fusion_evidence(rule, name, context)?;
            }
        }
        Ok((rule.modes.clone(), idx))
    }

    fn validate(&self) -> Result<(), String> {
        let mut contexts = BTreeSet::new();
        for tracker in self.trackers.values() {
            for c in &tracker.measured_on {
                contexts.insert(c.clone());
            }
        }
        let mut won = BTreeSet::new();
        for context in &contexts {
            let (_, rule_idx) = self.resolve(context)?;
            won.insert(rule_idx);
        }
        for (idx, rule) in self.rules.iter().enumerate() {
            if rule.modes.values().any(|m| m == "fused") && !won.contains(&idx) {
                let fused: Vec<&str> = rule
                    .modes
                    .iter()
                    .filter(|(_, m)| m.as_str() == "fused")
                    .map(|(k, _)| k.as_str())
                    .collect();
                return Err(format!(
                    "{}: {}: no measured context resolves to the rule fusing {} for {:?}",
                    self.file_name,
                    rule.name,
                    fused.join(", "),
                    rule.match_fields
                ));
            }
        }
        Ok(())
    }
}

pub fn parse_status_args(
    verb_args: &[String],
    passthrough: &[String],
) -> Result<TrackStatusArgs, String> {
    if !passthrough.is_empty() {
        return Err("track status does not accept passthrough arguments after --".to_string());
    }
    let mut out = TrackStatusArgs::default();
    let mut i = 0usize;
    while i < verb_args.len() {
        let tok = verb_args[i].as_str();
        if tok == "--sim" {
            out.sim = true;
            i += 1;
            continue;
        }
        let (flag, val) = if let Some((k, v)) = tok.split_once('=') {
            (k, v.to_string())
        } else if matches!(tok, "--surface" | "--site" | "--contact" | "--tool") {
            let Some(next) = verb_args.get(i + 1) else {
                return Err(format!("option {tok} expects a value"));
            };
            i += 1;
            (tok, next.clone())
        } else {
            return Err(format!("unrecognized argument: {tok}"));
        };
        match flag {
            "--surface" => out.surface = Some(val),
            "--site" => out.site = Some(val),
            "--contact" => {
                if !CONTACTS.contains(&val.as_str()) {
                    return Err(format!(
                        "invalid --contact {val:?} (choose from {})",
                        CONTACTS.join(", ")
                    ));
                }
                out.contact = Some(val);
            }
            "--tool" => out.tool = Some(val),
            _ => return Err(format!("unrecognized argument: {tok}")),
        }
        i += 1;
    }
    Ok(out)
}

pub fn parse_yaml_doc(text: &str) -> Result<Value, String> {
    serde_yaml::from_str(text).map_err(|e| e.to_string())
}

// --- Catalogue and profile loading --------------------------------------------

fn valid_context_value(key: &str, val: &Value) -> bool {
    if val.is_null() {
        return key == "tool";
    }
    let Some(s) = val.as_str() else {
        return false;
    };
    !s.trim().is_empty() && (key != "contact" || CONTACTS.contains(&s))
}

fn load_surfaces(repo: &Path) -> Result<BTreeSet<String>, String> {
    let path = repo.join("config/substrates.yaml");
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc = parse_yaml_doc(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let obj = doc
        .as_object()
        .ok_or_else(|| format!("{}: expected mapping", path.display()))?;
    Ok(obj
        .keys()
        .filter(|k| k.as_str() != "schema_version")
        .cloned()
        .collect())
}

fn one_of(file: &str, tracker: &str, key: &str, val: Option<&Value>, allowed: &[&str]) -> Result<String, String> {
    let Some(s) = val.and_then(Value::as_str) else {
        return Err(format!("{file}: {tracker}: {key} is {val:?}, not one of {allowed:?}"));
    };
    if !allowed.contains(&s) {
        return Err(format!("{file}: {tracker}: {key} is {s:?}, not one of {allowed:?}"));
    }
    Ok(s.to_string())
}

fn load_trackers(repo: &Path, surfaces: &BTreeSet<String>) -> Result<BTreeMap<String, Tracker>, String> {
    let path = repo.join("config/trackers.yaml");
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("trackers.yaml");
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc = parse_yaml_doc(&text).map_err(|e| format!("{fname}: {e}"))?;
    let obj = doc
        .as_object()
        .ok_or_else(|| format!("{fname}: expected mapping"))?;
    if obj.get("schema_version").and_then(Value::as_i64) != Some(SCHEMA_VERSION) {
        return Err(format!("{fname}: schema_version is not {SCHEMA_VERSION}"));
    }

    let mut out = BTreeMap::new();
    for (name, raw_val) in obj {
        if name == "schema_version" {
            continue;
        }
        let raw = raw_val
            .as_object()
            .ok_or_else(|| format!("{fname}: {name}: entry must be a mapping"))?;
        for k in raw.keys() {
            if !TRACKER_KEYS.contains(&k.as_str()) {
                return Err(format!("{fname}: {name}: unknown keys [{k:?}]"));
            }
        }
        for req in TRACKER_KEYS {
            if *req != "filter" && !raw.contains_key(*req) {
                return Err(format!("{fname}: {name}: missing [{req:?}]"));
            }
        }
        let measures = one_of(fname, name, "measures", raw.get("measures"), MEASURES)?;
        let _ = one_of(fname, name, "reference", raw.get("reference"), REFERENCES)?;
        let _ = one_of(fname, name, "sensor", raw.get("sensor"), SENSORS)?;
        let status = one_of(fname, name, "status", raw.get("status"), STATUSES)?;

        let err_obj = raw
            .get("error")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("{fname}: {name}: error must be a mapping"))?;
        for k in err_obj.keys() {
            if !ERROR_KEYS.contains(&k.as_str()) {
                return Err(format!("{fname}: {name}: unknown error keys [{k:?}]"));
            }
        }
        if err_obj.contains_key("sigma_m") == err_obj.contains_key("median_m") {
            return Err(format!("{fname}: {name}: error gives exactly one of sigma_m and median_m"));
        }
        if let Some(per) = err_obj.get("per") {
            let _ = one_of(fname, name, "error.per", Some(per), COUNTS)?;
        }
        let has_filter = raw
            .get("filter")
            .and_then(Value::as_object)
            .is_some_and(|m| !m.is_empty());
        if (status == "fused") != has_filter {
            return Err(format!(
                "{fname}: {name}: a fused tracker, and no other, names its page-filter parameters"
            ));
        }

        let rows = raw
            .get("measured_on")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{fname}: {name}: measured_on must be a list"))?;
        if rows.is_empty() {
            return Err(format!(
                "{fname}: {name}: no context: a number nobody measured anywhere is not an entry"
            ));
        }

        let mut evidence_in = BTreeMap::new();
        let mut measured_on = Vec::new();
        for row_val in rows {
            let row = row_val
                .as_object()
                .ok_or_else(|| format!("{fname}: {name}: measured_on row must be a mapping"))?;
            let ev = one_of(fname, name, "evidence", row.get("evidence"), EVIDENCE)?;
            let mut fields = BTreeMap::new();
            for (k, v) in row {
                if k == "sigma_m" || k == "evidence" {
                    continue;
                }
                if !CONTEXT_FIELDS.contains(&k.as_str()) {
                    return Err(format!("{fname}: {name}: invalid measured context fields [{k:?}]"));
                }
                if !valid_context_value(k, v) {
                    return Err(format!("{fname}: {name}: invalid measured context values for [{k:?}]"));
                }
                fields.insert(k.as_str(), v);
            }
            for req in ["surface", "site", "contact"] {
                if !fields.contains_key(req) {
                    return Err(format!("{fname}: {name}: invalid measured context fields"));
                }
            }
            let surface = fields["surface"].as_str().unwrap().to_string();
            if !surfaces.contains(&surface) {
                return Err(format!("{fname}: {name}: unknown surface {surface:?}"));
            }
            let ctx = Context {
                surface,
                site: fields["site"].as_str().unwrap().to_string(),
                contact: fields["contact"].as_str().unwrap().to_string(),
                tool: fields
                    .get("tool")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
            };
            if evidence_in.contains_key(&ctx) {
                return Err(format!("{fname}: {name}: duplicate measured context {ctx:?}"));
            }
            evidence_in.insert(ctx.clone(), ev);
            measured_on.push(ctx);
        }

        out.insert(
            name.clone(),
            Tracker {
                measures,
                status,
                measured_on,
                evidence_in,
            },
        );
    }
    Ok(out)
}

fn load_profiles(
    repo: &Path,
    trackers: BTreeMap<String, Tracker>,
    surfaces: &BTreeSet<String>,
    simulator: bool,
) -> Result<Profiles, String> {
    let path = repo.join("config/tracking-profiles.yaml");
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("tracking-profiles.yaml")
        .to_string();
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc = parse_yaml_doc(&text).map_err(|e| format!("{fname}: {e}"))?;
    let obj = doc
        .as_object()
        .ok_or_else(|| format!("{fname}: expected schema_version {SCHEMA_VERSION} and rules"))?;
    if obj.len() != 2
        || obj.get("schema_version").and_then(Value::as_i64) != Some(SCHEMA_VERSION)
        || !obj.contains_key("rules")
    {
        return Err(format!("{fname}: expected schema_version {SCHEMA_VERSION} and rules"));
    }
    let raw_rules = obj["rules"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| format!("{fname}: expected an ordered, nonempty list of rules"))?;

    let tracker_names: BTreeSet<&String> = trackers.keys().collect();
    let mut rules = Vec::with_capacity(raw_rules.len());
    for entry in raw_rules {
        let map = entry
            .as_object()
            .ok_or_else(|| format!("{fname}: each rule needs name, match and modes"))?;
        if map.len() != 3
            || !map.contains_key("name")
            || !map.contains_key("match")
            || !map.contains_key("modes")
        {
            return Err(format!("{fname}: each rule needs name, match and modes"));
        }
        let name = map["name"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| format!("{fname}: each rule needs a nonempty name"))?
            .to_string();
        let match_obj = map["match"]
            .as_object()
            .ok_or_else(|| format!("{fname}: {name}: match must map context fields to values"))?;
        let mut match_fields = BTreeMap::new();
        for (k, v) in match_obj {
            if !CONTEXT_FIELDS.contains(&k.as_str()) {
                return Err(format!("{fname}: {name}: match must map context fields to values"));
            }
            if !valid_context_value(k, v) {
                return Err(format!("{fname}: {name}: invalid context pattern value"));
            }
            if k == "surface"
                && let Some(s) = v.as_str()
                && !surfaces.contains(s)
            {
                return Err(format!("{fname}: {name}: unknown surface {s:?}"));
            }
            match_fields.insert(k.clone(), v.as_str().map(str::to_owned));
        }
        let modes_obj = map["modes"]
            .as_object()
            .ok_or_else(|| format!("{fname}: {name}: modes must name every catalogue tracker"))?;
        let mode_keys: BTreeSet<&String> = modes_obj.keys().collect();
        if mode_keys != tracker_names {
            return Err(format!("{fname}: {name}: modes must name every catalogue tracker"));
        }
        let mut modes = BTreeMap::new();
        for (tk, mv) in modes_obj {
            let Some(ms) = mv.as_str() else {
                return Err(format!("{fname}: {name}: each mode must be off, shadow or fused"));
            };
            if !MODES.contains(&ms) {
                return Err(format!("{fname}: {name}: each mode must be off, shadow or fused"));
            }
            modes.insert(tk.clone(), ms.to_string());
        }
        rules.push(Rule {
            name,
            match_fields,
            modes,
        });
    }

    let profiles = Profiles {
        rules,
        trackers,
        file_name: fname,
        simulator,
    };
    profiles.validate()?;
    Ok(profiles)
}

fn workspace_context(
    repo: &Path,
    surfaces: &BTreeSet<String>,
    args: &TrackStatusArgs,
) -> Result<Context, String> {
    let ws_path = repo.join("config/workspace.yaml");
    let ws_text = fs::read_to_string(&ws_path).map_err(|e| format!("{}: {e}", ws_path.display()))?;
    let ws_val = parse_yaml_doc(&ws_text).map_err(|e| format!("{}: {e}", ws_path.display()))?;
    let ws = ws_val.as_object();

    let ws_substrate = ws
        .and_then(|m| m.get("page"))
        .and_then(Value::as_object)
        .and_then(|p| p.get("substrate"))
        .and_then(Value::as_str);
    let mut resolved_surface = args
        .surface
        .as_deref()
        .or(ws_substrate)
        .unwrap_or("")
        .to_string();
    if !surfaces.contains(&resolved_surface) {
        resolved_surface = if surfaces.contains("silicon_skin") {
            "silicon_skin".to_string()
        } else {
            surfaces
                .iter()
                .next()
                .cloned()
                .ok_or("config/substrates.yaml defines no surfaces")?
        };
    }

    let resolved_site = match &args.site {
        Some(s) => s.clone(),
        None if resolved_surface == "silicon_skin" => "mount".to_string(),
        None => "forearm".to_string(),
    };

    let motion_path = repo.join("ros/tatbot_motion/config/motion.yaml");
    let pen_mode = if motion_path.is_file() {
        let mtext = fs::read_to_string(&motion_path)
            .map_err(|e| format!("{}: {e}", motion_path.display()))?;
        let mval = parse_yaml_doc(&mtext)
            .map_err(|e| format!("{}: {e}", motion_path.display()))?;
        mval.as_object()
            .and_then(|m| m.get("pen"))
            .and_then(Value::as_object)
            .and_then(|p| p.get("mode"))
            .and_then(Value::as_str)
            .unwrap_or("hover")
            .to_string()
    } else {
        "hover".to_string()
    };
    let resolved_contact = match &args.contact {
        Some(c) => c.clone(),
        None if pen_mode == "hover" => "hover".to_string(),
        None => "ink".to_string(),
    };

    let mut resolved_tool = args.tool.clone();
    if resolved_tool.is_none()
        && let Some(tool_id) = ws
            .and_then(|m| m.get("xarm"))
            .and_then(Value::as_object)
            .and_then(|x| x.get("tool_id"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
    {
        let tool_path = repo.join("config/tools").join(format!("{tool_id}.yaml"));
        if tool_path.is_file() {
            let ttext = fs::read_to_string(&tool_path)
                .map_err(|e| format!("{}: {e}", tool_path.display()))?;
            let tmap = crate::tools::parse_yaml(&ttext)
                .map_err(|e| format!("{}: {e}", tool_path.display()))?;
            resolved_tool = tmap
                .get("kind")
                .and_then(Value::as_str)
                .map(str::to_owned);
        }
    }

    Ok(Context {
        surface: resolved_surface,
        site: resolved_site,
        contact: resolved_contact,
        tool: resolved_tool,
    })
}

pub fn exec_status(
    ctx: &Ctx,
    verb_args: &[String],
    passthrough: &[String],
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let args = match parse_status_args(verb_args, passthrough) {
        Ok(a) => a,
        Err(msg) => return emit_error(ctx.json, EXIT_USAGE, None, &msg, None, stderr),
    };
    let surfaces = match load_surfaces(&ctx.repo) {
        Ok(s) => s,
        Err(msg) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &msg, None, stderr),
    };
    let context = match workspace_context(&ctx.repo, &surfaces, &args) {
        Ok(c) => c,
        Err(msg) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &msg, None, stderr),
    };
    let trackers = match load_trackers(&ctx.repo, &surfaces) {
        Ok(t) => t,
        Err(msg) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &msg, None, stderr),
    };
    let profiles = match load_profiles(&ctx.repo, trackers, &surfaces, args.sim) {
        Ok(p) => p,
        Err(msg) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &msg, None, stderr),
    };
    let (modes, rule_idx) = match profiles.resolve(&context) {
        Ok(r) => r,
        Err(msg) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &msg, None, stderr),
    };
    let rule_name = &profiles.rules[rule_idx].name;

    if ctx.json {
        #[derive(Serialize)]
        struct ContextJson<'a> {
            surface: &'a str,
            site: &'a str,
            contact: &'a str,
            tool: Option<&'a str>,
        }
        #[derive(Serialize)]
        struct ModeInfoJson<'a> {
            mode: &'a str,
            measures: &'a str,
            evidence: Option<&'a str>,
        }
        #[derive(Serialize)]
        struct StatusJson<'a> {
            context: ContextJson<'a>,
            rule: &'a str,
            simulator: bool,
            modes: BTreeMap<&'a str, ModeInfoJson<'a>>,
        }
        let mut modes_map = BTreeMap::new();
        for (name, mode) in &modes {
            let tracker = &profiles.trackers[name];
            modes_map.insert(
                name.as_str(),
                ModeInfoJson {
                    mode: mode.as_str(),
                    measures: tracker.measures.as_str(),
                    evidence: tracker.evidence_for(&context),
                },
            );
        }
        let payload = StatusJson {
            context: ContextJson {
                surface: &context.surface,
                site: &context.site,
                contact: &context.contact,
                tool: context.tool.as_deref(),
            },
            rule: rule_name,
            simulator: args.sim,
            modes: modes_map,
        };
        let rendered = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string());
        let _ = writeln!(stdout, "{rendered}");
        return EXIT_OK;
    }

    let tool_disp = context.tool.as_deref().unwrap_or("unspecified");
    let mode_disp = if args.sim { "simulator" } else { "rig" };
    let _ = writeln!(
        stdout,
        "context: surface={} site={} contact={} tool={tool_disp}",
        context.surface, context.site, context.contact
    );
    let _ = writeln!(stdout, "rule:    {rule_name} ({mode_disp})");
    for (name, mode) in &modes {
        let tracker = &profiles.trackers[name];
        let ev = tracker.evidence_for(&context).unwrap_or("baseline/none");
        let _ = writeln!(
            stdout,
            "  {name:<18} {mode:<7} ({}, evidence={ev})",
            tracker.measures
        );
    }
    EXIT_OK
}
