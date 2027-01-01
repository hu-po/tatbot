use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::gates;
use crate::nodes::{self, NodeMap};
use crate::{Ctx, EXIT_NAMES_TABLE, VERSION, shell_join};

pub const OFFLINE: &str = "offline";
pub const SENSOR: &str = "sensor";
// Legacy plans still take every motion gate. No current command advertises this tier.
pub const MOTION_HUMAN: &str = "motion-human";
pub const MOTION_AUTO: &str = "motion-auto";
pub const MUTATES_CONFIG: &str = "mutates-config";
pub const REMOTE: &str = "remote";

pub const OWNER: &str = "owner";
pub const PREFER_LOCAL: &str = "prefer-local";

pub const GATE_ESTOP: &str = "e-stop override flags refused (CLI: estop_guard)";
pub const GATE_PROFILE: &str = "complete hardware profile required (CLI: profile)";
pub const GATE_TOOL: &str =
    "tool named to the launcher: --ee-tool, else TATBOT_EE_TOOL, else the owner's fitted tool";

pub const TIERS: &[&str] = &[
    OFFLINE,
    SENSOR,
    MOTION_AUTO,
    MUTATES_CONFIG,
    REMOTE,
];

pub fn tier_meaning(tier: &str) -> &'static str {
    match tier {
        OFFLINE => "files only",
        SENSOR => "hardware observations",
        MOTION_HUMAN => "arm moves under direct human guidance",
        MOTION_AUTO => "arm moves autonomously",
        MUTATES_CONFIG => "writes a tracked config file from a measurement",
        REMOTE => "changes another node or a long-running service",
        _ => "unknown",
    }
}

pub fn tier_gates(tier: &str) -> &'static [&'static str] {
    match tier {
        MOTION_HUMAN | MOTION_AUTO => &[GATE_ESTOP, GATE_PROFILE],
        MUTATES_CONFIG => &["writes a tracked config file; commit the result"],
        REMOTE => &["names the target node/service in the plan"],
        _ => &[],
    }
}

pub fn is_motion_tier(tier: &str) -> bool {
    tier == MOTION_HUMAN || tier == MOTION_AUTO
}

#[derive(Debug, Clone, Copy)]
pub struct NounMeta {
    pub noun: &'static str,
    pub group: &'static str,
    pub summary: &'static str,
}

pub fn all_nouns() -> Vec<NounMeta> {
    crate::catalog::NOUNS.clone()
}

#[derive(Debug, Clone)]
pub struct Verb {
    pub noun: &'static str,
    pub verb: &'static str,
    pub tier: &'static str,
    pub summary: &'static str,
    pub group: &'static str,
    pub role: Option<&'static str>,
    pub wraps: &'static [&'static str],
    pub doc: Option<&'static str>,
    pub example: &'static [&'static str],
    pub needs_tool: bool,
    pub passthrough: Option<&'static str>,
    pub tty: bool,
    pub auto_hop: bool,
    pub routing: &'static str,
    pub sync: bool,
    pub native: bool,
    pub output: &'static str,
    pub visibility: &'static str,
    pub audience: &'static str,
    pub disposition: &'static str,
    pub effects: &'static [&'static str],
    pub invariants: &'static [&'static str],
}

impl Verb {
    pub fn full_name(&self) -> String {
        if self.verb.is_empty() {
            self.noun.to_string()
        } else {
            format!("{} {}", self.noun, self.verb)
        }
    }

    pub(crate) fn example_command(&self) -> String {
        let mut cmd = format!("tatbot {}", self.full_name());
        for arg in self.example {
            cmd.push(' ');
            cmd.push_str(&nodes::shell_quote(arg));
        }
        cmd
    }

    pub fn is_wrist_capture(&self) -> bool {
        (self.noun, self.verb) == ("vision", "capture")
    }

    pub fn role_from(&self) -> Option<&'static str> {
        self.is_wrist_capture().then_some("the xArm wrist camera owner (the vision registry's `owner_role`)")
    }

    pub(crate) fn passthrough_policy(&self) -> &'static str {
        if self.passthrough.is_none() {
            return "none";
        }
        if crate::options::declaration(&self.full_name())["fields"].is_null() { "remainder" } else { "explicit" }
    }

    fn output_modes(&self) -> Value {
        crate::options::declaration(&self.full_name()).get("output_modes").cloned().unwrap_or_else(||json!({}))
    }

    pub fn gates(&self) -> Vec<&'static str> {
        let mut g = Vec::new();
        if is_motion_tier(self.tier) {
            g.push(GATE_ESTOP);
            g.push(GATE_PROFILE);
        }
        if self.needs_tool {
            g.push(GATE_TOOL);
        }
        if self.tier == MUTATES_CONFIG || self.tier == REMOTE {
            g.extend_from_slice(tier_gates(self.tier));
        }
        g
    }

    pub fn available(&self, repo: &Path) -> bool {
        self.wraps.is_empty() || self.wraps.iter().all(|w| repo.join(w).exists())
    }
}

#[derive(Debug, Clone)]
pub struct Plan {
    pub kind: String,
    pub argv: Vec<String>,
    pub cwd: Option<PathBuf>,
    pub env: BTreeMap<String, String>,
    pub notes: Vec<String>,
}

pub fn all_verbs() -> Vec<Verb> {
    crate::catalog::VERBS.clone()
}

pub fn available_verbs(repo: &Path) -> Vec<Verb> {
    all_verbs().into_iter().filter(|v| v.available(repo)).collect()
}

fn available_noun_meta(verbs: &[Verb]) -> impl Iterator<Item = NounMeta> + '_ {
    all_nouns().into_iter().filter(|meta| verbs.iter().any(|v| v.noun == meta.noun))
}

pub fn available_nouns(repo: &Path) -> Vec<String> {
    available_noun_meta(&available_verbs(repo)).map(|meta| meta.noun.to_string()).collect()
}

pub fn noun_summary(noun: &str) -> &'static str {
    all_nouns()
        .into_iter()
        .find(|n| n.noun == noun)
        .map(|n| n.summary)
        .unwrap_or("")
}

pub fn is_pure_passthrough(repo: &Path, noun: &str) -> bool {
    let vs: Vec<Verb> = available_verbs(repo)
        .into_iter()
        .filter(|v| v.noun == noun)
        .collect();
    vs.len() == 1 && vs[0].verb.is_empty() && vs[0].passthrough.is_some()
}

pub fn resolve_verb(repo: &Path, noun: &str, own: &[String]) -> Option<Verb> {
    matching_verb(available_verbs(repo), noun, own)
}

// Parsing precedes checkout discovery. Only the command grammar matters here.
pub(crate) fn takes_remainder(noun: &str, own: &[String]) -> bool {
    matching_verb(all_verbs(), noun, own).is_some_and(|v| v.passthrough_policy() == "remainder")
}

pub(crate) fn matching_verb(verbs: Vec<Verb>, noun: &str, own: &[String]) -> Option<Verb> {
    let mut best: Option<(usize, Verb)> = None;
    for v in verbs.into_iter().filter(|v| v.noun == noun) {
        let toks: Vec<&str> = v.verb.split_whitespace().collect();
        if own.len() >= toks.len()
            && toks
                .iter()
                .zip(own.iter())
                .all(|(expected, actual)| *expected == actual.as_str())
            && best.as_ref().is_none_or(|(len, _)| toks.len() > *len)
        {
            best = Some((toks.len(), v));
        }
    }
    best.map(|(_, v)| v)
}

fn matching_chars(a: &[u8], b: &[u8]) -> usize {
    let mut best_len = 0;
    let mut best_i = 0;
    let mut best_j = 0;
    let mut prev = vec![0usize; b.len() + 1];
    for (i, &ac) in a.iter().enumerate() {
        let mut curr = vec![0usize; b.len() + 1];
        for (j, &bc) in b.iter().enumerate() {
            if ac == bc {
                let len = prev[j] + 1;
                curr[j + 1] = len;
                if len > best_len {
                    best_len = len;
                    best_i = i + 1 - len;
                    best_j = j + 1 - len;
                }
            }
        }
        prev = curr;
    }
    if best_len == 0 {
        return 0;
    }
    best_len
        + matching_chars(&a[..best_i], &b[..best_j])
        + matching_chars(&a[best_i + best_len..], &b[best_j + best_len..])
}

fn similarity(a: &str, b: &str) -> f64 {
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    (2 * matching_chars(a.as_bytes(), b.as_bytes())) as f64 / total as f64
}

pub fn suggest_noun(repo: &Path, token: &str) -> Option<String> {
    let mut owners: Vec<String> = available_verbs(repo)
        .into_iter()
        .filter(|v| v.verb.split_whitespace().any(|tok| tok == token))
        .map(|v| v.full_name())
        .collect();
    owners.sort();
    owners.dedup();
    if !owners.is_empty() {
        let shown: Vec<String> = owners
            .into_iter()
            .take(2)
            .map(|n| format!("tatbot {n}"))
            .collect();
        return Some(format!(" (did you mean: {}?)", shown.join(", ")));
    }
    let mut scored: Vec<(f64, String)> = available_nouns(repo)
        .into_iter()
        .filter_map(|cand| {
            let score = similarity(token, &cand);
            (score >= 0.7).then_some((score, cand))
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let close: Vec<String> = scored.into_iter().take(2).map(|(_, n)| n).collect();
    if !close.is_empty() {
        return Some(format!(" (did you mean: {}?)", close.join(", ")));
    }
    None
}

pub fn missing_verb_help(repo: &Path, noun: &str) -> String {
    let everyday: Vec<Verb> = available_verbs(repo)
        .into_iter()
        .filter(|v| v.noun == noun && v.audience == "primary")
        .collect();
    if everyday.is_empty() {
        return format!(" (`tatbot {noun} --help-all` lists its commands)");
    }
    let mut out = String::new();
    for v in everyday.iter().take(5) {
        let row = crate::options::resolved(repo, &v.full_name());
        let example = row["example"].as_str().map(str::to_owned).unwrap_or_else(|| v.example_command());
        out.push_str(&format!("\n  {example}\n      {}", v.summary));
    }
    if everyday.len() > 5 {
        out.push_str(&format!("\n  … `tatbot {noun} --help` for the rest"));
    }
    out
}

pub fn print_root_usage(repo: &Path, show_all: bool, out: &mut dyn Write) {
    let verbs = available_verbs(repo);
    let _ = writeln!(
        out,
        "usage: tatbot [global flags] <noun> [verb] [args] [-- passthrough]\n"
    );
    let mut hidden = 0usize;
    let nouns = all_nouns();
    for (group, title) in [
        ("operator", "Operator work"),
        ("development", "Offline development"),
        ("administration", "Administration"),
    ] {
        let _ = writeln!(out, "{title}:");
        for meta in &nouns {
            let n_verbs: Vec<&Verb> = verbs.iter().filter(|v| v.noun == meta.noun).collect();
            if !n_verbs.iter().any(|v| v.group == group) {
                continue;
            }
            let mut tiers: Vec<&str> = Vec::new();
            for t in TIERS {
                if n_verbs.iter().any(|v| v.tier == *t) {
                    tiers.push(*t);
                }
            }
            let _ = writeln!(
                out,
                "  {:<11} {:<52} [{}]",
                meta.noun,
                meta.summary,
                tiers.join(", ")
            );
            if !show_all {
                hidden += n_verbs.iter().filter(|v| v.audience != "primary").count();
                continue;
            }
            for v in n_verbs {
                let mark = if v.audience == "primary" {
                    String::new()
                } else {
                    format!("  ({})", v.audience)
                };
                let label = if v.verb.is_empty() { "(bare)" } else { v.verb };
                let summ: String = v.summary.chars().take(60).collect();
                let _ = writeln!(out, "      {label:<24} {summ}{mark}");
            }
        }
        let _ = writeln!(out);
    }
    let _ = writeln!(
        out,
        "Examples: tatbot status; tatbot ros status; tatbot logs last ros-draw\n"
    );
    let _ = writeln!(
        out,
        "global flags (before `--`; valued flags accept `--flag value` or `--flag=value`):\n  --json            machine-readable output; refusals are one JSON line on stderr\n  --dry-run         resolve node, tool and gates, print the exact command, exec nothing\n  --on <node>       run this command on another node over ssh (config/nodes.json);\n                    a routed command already goes to its fleet role's owner\n  --ee-tool <id>    the tool in the mount (or TATBOT_EE_TOOL); omitted, the\n                    execution owner's configured fitted tool is used\n  --explain         print the verb's tier, gates, invariants and docs, then exit\n  --help-all        help including advanced, compatibility, internal and\n                    experimental commands (nothing is hidden from the schema)\n  -q                suppress routing and tool-selection notices\n  -v                accepted globally without extra CLI output\n                    In a backend remainder, -q and -v go to the backend.\n  --version         before the noun only\n\nexit codes:\n  0 ok   1 tool failed   2 usage   3 safety gate refused   4 wrong node\n  5 hardware unreachable   6 busy\n"
    );
    if hidden > 0 {
        let _ = writeln!(
            out,
            "Ordinary help shows everyday commands. {hidden} advanced, compatibility, internal and\nexperimental commands are one flag away: `tatbot --help-all`, or `tatbot <noun> --help-all`.\nEvery one of them is in `tatbot schema --json`.\n"
        );
    }
    let _ = writeln!(
        out,
        "`tatbot <noun> --help` lists its verbs; `tatbot <noun> <verb> --explain` says what it can do."
    );
}

pub fn print_noun_usage(repo: &Path, noun: &str, show_all: bool, out: &mut dyn Write) {
    let _ = writeln!(out, "usage: tatbot {noun} <verb> [args] [-- passthrough]\n");
    let _ = writeln!(out, "{}\n", noun_summary(noun));
    let verbs: Vec<Verb> = available_verbs(repo)
        .into_iter()
        .filter(|v| v.noun == noun)
        .collect();
    let mut hidden = 0usize;
    for v in &verbs {
        if !show_all && v.audience != "primary" {
            hidden += 1;
            continue;
        }
        let label = if v.verb.is_empty() { "(bare)" } else { v.verb };
        let _ = writeln!(out, "  {label:<20} [{}] {}", v.tier, v.summary);
    }
    if hidden > 0 {
        let _ = writeln!(
            out,
            "\n{hidden} more command(s) here: `tatbot {noun} --help-all` (all of them are in `tatbot schema --json`)"
        );
    }
}

pub(crate) fn operation_metadata(verb: &Verb, role: Option<&str>, remote: bool, plan: Option<&Plan>) -> (Vec<String>, Value) {
    let mut eff: BTreeSet<String> = verb.effects.iter().map(|s| (*s).to_string()).collect();
    if remote {
        eff.insert("remote_exec".to_string());
    }
    if let Some(p) = plan
        && let Some(first) = p.argv.first()
        && matches!(
            Path::new(first).file_name().and_then(|s| s.to_str()),
            Some("uv") | Some("cargo")
        )
    {
        eff.insert("network".to_string());
        eff.insert("write_files".to_string());
        eff.insert("environment_setup".to_string());
    }
    let effects: Vec<String> = eff.into_iter().collect();
    let network = effects
        .iter()
        .any(|e| matches!(e.as_str(), "network" | "remote_exec" | "remote_write"));
    let gpu = effects.iter().any(|e| e == "gpu");
    let env_setup = effects.iter().any(|e| e == "environment_setup");
    let collector = matches!((verb.noun, verb.verb), ("body", "audit" | "bootstrap"));
    let native = verb.native || (verb.noun == "ros" && (crate::ros_runtime::owns(verb.verb) || plan.is_some_and(|p| p.kind == "native")));
    let req = json!({
        "role": role,
        "network": network,
        "gpu": gpu,
        "auto_hop": verb.auto_hop,
        "sync": verb.sync,
        "tty": verb.tty,
        "environment": if collector { "native-stdlib" } else if native { "native-rust" } else { "backend-owned; see plan argv" },
        "dependency_setup": if env_setup {
            "runtime may install dependencies, build artifacts, and write caches"
        } else if collector || native {
            "none"
        } else {
            "backend-owned; provisioning may use network and caches"
        },
        "capability_check": "at execution; planning does not probe interpreters",
    });
    (effects, req)
}

pub(crate) fn tool_selection(ctx: &Ctx, verb: &Verb, hop_to: Option<&str>) -> Value {
    if !verb.needs_tool && ctx.ee_tool.is_none() {
        return Value::Null;
    }
    let deferred = hop_to.is_some() && ctx.ee_tool.is_none();
    let source = if deferred {
        None
    } else {
        ctx.tool_source.as_deref()
    };
    json!({
        "id": if deferred { Value::Null } else { ctx.ee_tool.as_deref().map_or(Value::Null, |s| json!(s)) },
        "source": source,
        "source_label": source.map(gates::tool_source_label),
        "deferred": deferred,
        "resolved_on": if deferred { hop_to.unwrap_or(&ctx.node) } else { &ctx.node },
    })
}

pub fn print_plan(
    ctx: &Ctx,
    verb: &Verb,
    plan: &Plan,
    hop_to: Option<&str>,
    role: Option<&str>,
    nmap: &NodeMap,
    out: &mut dyn Write,
) {
    let (mut effects, mut requirements) = operation_metadata(verb, role, hop_to.is_some(), Some(plan));
    let mut args = ctx.invocation.command_tokens.iter().skip(1).chain(&ctx.invocation.passthrough);
    match (verb.noun, verb.verb) {
        #[cfg(tatbot_private_nouns)]
        ("sim2", _) if hop_to.is_none() => {
            if plan.kind=="native" {effects=vec!["read_files".into()];}
            else if !plan.argv.contains(&ctx.repo_path("scripts/lib/gpu_lease.py")){effects.retain(|s|s!="gpu");}
        }
        ("deploy", _) if args.any(|s|s=="--build-only") => effects.retain(|s|!matches!(s.as_str(),"write_config"|"stop_process"|"sensor_read")),
        ("inkgen", "ctl") if matches!(args.nth(1).map(String::as_str), Some("status"|"logs")) =>
            effects.retain(|s| !matches!(s.as_str(),"start_process"|"stop_process"|"gpu"|"write_files")),
        ("inkgen", "deploy") if args.any(|a|a=="--prepare-dir"||a.starts_with("--prepare-dir=")) =>
            effects.retain(|s| !matches!(s.as_str(),"remote_write"|"network")),
        ("vision", "snapshot") if !args.any(|s| s=="--out" || s.starts_with("--out=")) => effects.retain(|s| s!="write_files"),
        ("body", "audit") if !args.any(|s| s=="--output" || s.starts_with("--output=")) => effects.retain(|s| s!="write_files"),
        ("ros", _) => crate::ros_plans::refine_effects(ctx, verb, &mut effects),
        ("logs", "") => {
            let read_only = match args.next().map(String::as_str) {
                Some("root" | "list" | "last" | "show" | "tail" | "count" | "du") => true,
                Some("prune") => !args.any(|arg| arg == "--yes"),
                _ => false,
            };
            if read_only {
                effects.retain(|s| !matches!(s.as_str(), "write_files" | "delete_files"));
            }
        }
        ("status", "") if hop_to.is_none() && !args.any(|arg| arg == "--fleet") => {
            effects.retain(|s| s != "remote_exec");
        }
        ("track", "replay")
            if args.any(|arg| arg == "--no-dense")
                && plan
                    .argv
                    .first()
                    .and_then(|p| Path::new(p).file_name())
                    .and_then(|s| s.to_str())
                    != Some("uv") =>
        {
            effects.retain(|s| s != "network");
        }
        _ => {}
    }
    requirements["network"]=json!(effects.iter().any(|e|matches!(e.as_str(),"network"|"remote_exec"|"remote_write")));
    requirements["gpu"]=json!(effects.iter().any(|e|e=="gpu"));
    if ctx.json {
        let payload = json!({
            "schema": "tatbot.cli-plan/2",
            "kind": plan.kind,
            "effects": effects,
            "requirements": requirements,
            "passthrough": if verb.passthrough_policy()=="remainder" {
                ctx.invocation.command_tokens.iter().skip(verb.full_name().split_whitespace().count())
                    .chain(&ctx.invocation.passthrough).collect::<Vec<_>>()
            } else {ctx.invocation.passthrough.iter().collect::<Vec<_>>()},
            "invocation": ctx.invocation.command_tokens,
            "dry_run": true,
            "verb": verb.full_name(),
            "tier": verb.tier,
            "node": ctx.node,
            "hop": hop_to,
            "role": role,
            "argv": plan.argv,
            "cwd": plan.cwd.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "env": plan.env,
            "gates": verb.gates(),
            "wraps": crate::options::declaration(&verb.full_name()).get("wraps").cloned().unwrap_or_else(||json!(verb.wraps)),
            "notes": plan.notes,
            "launch_id": Value::Null,
            "tool": tool_selection(ctx, verb, hop_to),
        });
        let _ = writeln!(out, "{payload}");
        return;
    }
    let role_note = if let Some(r) = role {
        let ok = nodes::roles_of(nmap, &ctx.node).iter().any(|x| x == r);
        format!(" (needs role {r}: {})", if ok { "ok" } else { "MISSING" })
    } else {
        String::new()
    };
    let target = if verb.wraps.is_empty() {
        "(native)".to_string()
    } else {
        format!("→ {}", verb.wraps.join(", "))
    };
    let _ = writeln!(
        out,
        "tatbot {} [{}] {target}   dry run: nothing executed",
        verb.full_name(),
        verb.tier
    );
    let hop_suffix = hop_to.map(|h| format!(" → hop to {h}")).unwrap_or_default();
    let _ = writeln!(out, "  node   {}{role_note}{hop_suffix}", ctx.node);
    let selection = tool_selection(ctx, verb, hop_to);
    if !selection.is_null() {
        let id = selection["id"].as_str();
        let resolved_on = selection["resolved_on"].as_str().unwrap_or("");
        let label = selection["source_label"].as_str().unwrap_or("");
        let deferred = selection["deferred"].as_bool().unwrap_or(false);
        let who = id.map_or_else(|| format!("resolved on {resolved_on}"), str::to_owned);
        let src = if id.is_some() {
            format!(" ({label})")
        } else {
            String::new()
        };
        let def = if deferred {
            "  [deferred: nothing was asked of that node]"
        } else {
            ""
        };
        let _ = writeln!(out, "  tool   {who}{src}{def}");
    }
    if let Some(ref cwd) = plan.cwd {
        let _ = writeln!(out, "  cwd    {}", cwd.display());
    }
    for (k, v) in &plan.env {
        let _ = writeln!(out, "  env    {k}={v}");
    }
    for g in verb.gates() {
        let _ = writeln!(out, "  gate   {g}");
    }
    if plan.kind == "exec" {
        let _ = writeln!(out, "  exec   {}", shell_join(&plan.argv));
    } else {
        let _ = writeln!(out, "  native {}", verb.full_name());
    }
    for n in &plan.notes {
        let _ = writeln!(out, "  note   {n}");
    }
}

pub fn print_explain(ctx: &Ctx, verb: &Verb, nmap: &NodeMap, out: &mut dyn Write) {
    let targets = crate::options::Targets::new(&ctx.repo, nmap);
    let reference = targets.reference(verb);
    let where_nodes: Vec<String> = if let Some(r) = verb.role {
        targets.owners(nmap, r)
    } else {
        vec![verb.role_from().unwrap_or("any node").to_string()]
    };
    let example_str = reference["example"].as_str().unwrap();
    let (effects, requirements) = operation_metadata(verb, verb.role, false, None);
    if ctx.json {
        let payload = json!({
            "schema": "tatbot.cli-explain/2",
            "effects": effects,
            "requirements": requirements,
            "output": verb.output,
            "audience": verb.audience,
            "disposition": reference["disposition"],
            "verb": verb.full_name(),
            "tier": verb.tier,
            "tier_meaning": tier_meaning(verb.tier),
            "summary": reference["summary"],
            "role": verb.role,
            "role_from": verb.role_from(),
            "nodes": where_nodes,
            "gates": verb.gates(),
            "needs_tool": verb.needs_tool,
            "launch_id": false,
            "passthrough": verb.passthrough,
            "wraps": reference["wraps"],
            "doc": reference["doc"],
            "invariants": reference["invariants"],
            "example": example_str,
        });
        let _ = writeln!(
            out,
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_default()
        );
        return;
    }
    let _ = writeln!(out, "tatbot {} — {}", verb.full_name(), reference["summary"].as_str().unwrap());
    let _ = writeln!(out, "  tier       {}: {}", verb.tier, tier_meaning(verb.tier));
    let _ = writeln!(out, "  audience   {}: {}", verb.audience, reference["disposition"].as_str().unwrap());
    let role_suffix = verb.role.map(|r| format!("  (role {r})")).unwrap_or_default();
    let _ = writeln!(out, "  runs on    {}{role_suffix}", where_nodes.join(", "));
    for g in verb.gates() {
        let _ = writeln!(out, "  gate       {g}");
    }
    if let Some(pt) = verb.passthrough {
        let _ = writeln!(out, "  after --   passes through to {pt}");
    }
    let wraps: Vec<_> = reference["wraps"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
    if !wraps.is_empty() {
        let _ = writeln!(out, "  wraps      {}", wraps.join(", "));
    }
    if let Some(doc) = reference["doc"].as_str() {
        let _ = writeln!(out, "  docs       {doc}");
    }
    for inv in reference["invariants"].as_array().unwrap().iter().filter_map(Value::as_str) {
        let _ = writeln!(out, "  invariant  {inv}");
    }
    let _ = writeln!(out, "  example    {example_str}");
}

pub fn schema_json(repo: &Path, nmap: &NodeMap, version: i32) -> Result<Value, String> {
    if version != 1 && version != 2 {
        return Err("supported schema versions are 1 and 2".to_string());
    }
    let mut tiers = serde_json::Map::new();
    for t in TIERS {
        tiers.insert(
            (*t).to_string(),
            json!({ "meaning": tier_meaning(t), "gates": tier_gates(t) }),
        );
    }
    let mut exit_codes = serde_json::Map::new();
    for (code, name) in EXIT_NAMES_TABLE {
        exit_codes.insert(code.to_string(), json!(name));
    }
    let mut nodes_obj = serde_json::Map::new();
    for (n, rec) in nmap {
        nodes_obj.insert(n.clone(), rec.raw.clone());
    }
    let verbs = available_verbs(repo);
    let nouns_val: Vec<Value> = available_noun_meta(&verbs)
        .map(|n| json!({ "noun": n.noun, "summary": n.summary }))
        .collect();
    let targets = crate::options::Targets::new(repo, nmap);
    let verbs_val: Vec<Value> = verbs
        .into_iter()
        .map(|v| {
            let (effects, requirements) = operation_metadata(&v, v.role, false, None);
            let nodes_list = v.role.map(|r| targets.owners(nmap, r));
            let mut reference = targets.reference(&v);
            let mut row = json!({
                "name": v.full_name(),
                "noun": v.noun,
                "verb": v.verb,
                "tier": v.tier,
                "summary": reference["summary"].take(),
                "role": v.role,
                "role_from": v.role_from(),
                "nodes": nodes_list,
                "gates": v.gates(),
                "needs_tool": v.needs_tool,
                "launch_id": false,
                "passthrough": v.passthrough,
                "wraps": reference["wraps"].take(),
                "doc": reference["doc"].take(),
                "invariants": reference["invariants"].take(),
                "example": reference["example"].take(),
            });
            if version == 2
                && let Some(obj) = row.as_object_mut()
            {
                obj.insert("canonical_name".into(), json!(v.full_name()));
                obj.insert("deprecated".into(), Value::Null);
                obj.insert("group".into(), json!(v.group));
                obj.insert("visibility".into(), json!(v.visibility));
                obj.insert("audience".into(), json!(v.audience));
                obj.insert("disposition".into(), reference["disposition"].take());
                if !crate::direct::owns(v.noun) {
                    for key in ["arguments", "conflict_groups"] {
                        obj.insert(key.into(), reference[key].take());
                    }
                }
                obj.insert("effects".into(), json!(effects));
                obj.insert("requirements".into(), requirements);
                obj.insert("passthrough_policy".into(), json!(v.passthrough_policy()));
                obj.insert(
                    "output".into(),
                    json!({
                        "result": v.output,
                        "modes": v.output_modes(),
                        "dry_run": "json",
                        "explain": "json",
                        "errors": "CLI errors: JSON; backend exit codes/output preserved",
                    }),
                );
            }
            if version == 2 && crate::direct::owns(v.noun) {
                crate::direct::add_schema(&mut row);
            }
            row
        })
        .collect();
    let mut root = json!({
        "version": VERSION,
        "tiers": tiers,
        "exit_codes": exit_codes,
        "nodes": nodes_obj,
        "nouns": nouns_val,
        "verbs": verbs_val,
    });
    if version == 2
        && let Some(obj) = root.as_object_mut()
    {
        obj.insert("schema".into(), json!("tatbot.cli-schema/2"));
        obj.insert("schema_version".into(), json!(2));
    }
    Ok(root)
}
