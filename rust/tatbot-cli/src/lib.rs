mod artwork;
mod catalog;
mod reference;
mod command_help;
mod artwork_tools;
pub mod calib_due;
pub mod cli_identity;
pub mod completion;
mod direct;
pub mod gates;
pub mod ink;
pub mod logs;
pub mod nodes;
mod options;
mod workers;
pub mod parser;
#[cfg(tatbot_private_nouns)]
pub mod private_nouns;
#[cfg(tatbot_private_nouns)]
mod private_workers;
pub mod profiles;
pub mod registry;
pub mod rig_turn;
mod ros_plans;
mod ros_runtime;
mod runlog;
pub mod status;
pub mod tool_sync;
pub mod tools;
pub mod track;
pub mod verbs;
mod vision;
#[cfg(tatbot_private_nouns)]
pub mod work;
mod workspace;

use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};

pub const COMPILED_FLAVOR: &str = if cfg!(tatbot_private_nouns) {
    "private"
} else {
    "public"
};
pub const COMPILED_DIGEST: &str = env!("TATBOT_CLI_INPUT_DIGEST");

pub fn compiled_identity() -> String {
    format!("tatbot-cli-fresh:{COMPILED_FLAVOR}:{COMPILED_DIGEST}")
}

pub const VERSION: &str = "0.9.0";

// Stable exit codes (docs/cli.md). Agents branch on these.
pub const EXIT_OK: i32 = 0;
pub const EXIT_TOOL_FAILED: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_GATE_REFUSED: i32 = 3;
pub const EXIT_WRONG_NODE: i32 = 4;
pub const EXIT_HW_UNREACHABLE: i32 = 5;
pub const EXIT_BUSY: i32 = 6;

pub const EXIT_NAMES_TABLE: &[(i32, &str)] = &[
    (EXIT_OK, "ok"),
    (EXIT_TOOL_FAILED, "underlying tool failed"),
    (EXIT_USAGE, "usage error"),
    (EXIT_GATE_REFUSED, "safety gate refused"),
    (EXIT_WRONG_NODE, "wrong node for this verb"),
    (EXIT_HW_UNREACHABLE, "hardware unreachable"),
    (EXIT_BUSY, "busy"),
];

pub fn exit_name(code: i32) -> &'static str {
    EXIT_NAMES_TABLE
        .iter()
        .find(|(value, _)| *value == code)
        .map_or("unknown", |(_, name)| *name)
}

fn checkout_at(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .find(|dir| dir.join("scripts/tatbot").is_file() && dir.join("config").is_dir())
        .map(Path::to_owned)
}

fn repo_override() -> Option<PathBuf> {
    env::var_os("TATBOT_REPO").filter(|raw| !raw.is_empty()).map(PathBuf::from)
}

pub fn repo_root() -> PathBuf {
    if let Some(raw) = repo_override() {
        let path = gates::expand_tilde(&raw);
        return path.canonicalize().unwrap_or(path);
    }
    if let Some(raw) = env::var_os("TATBOT_CLI_LAUNCHER_REPO").filter(|s| !s.is_empty()) {
        let path = PathBuf::from(raw);
        if let Some(root) = checkout_at(&path) {
            return root;
        }
    }
    if let Ok(exe) = env::current_exe()
        && let Some(root) = checkout_at(&exe)
    {
        return root;
    }
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    checkout_at(&cwd).unwrap_or(cwd)
}

#[derive(Debug, Clone)]
pub struct Ctx {
    pub repo: PathBuf,
    pub node: String,
    pub json: bool,
    pub dry_run: bool,
    pub on: Option<String>,
    pub ee_tool: Option<String>,
    pub tool_source: Option<String>,
    pub explain: bool,
    pub quiet: bool,
    pub verbose: bool,
    pub no_hop: bool,
    pub argv: Vec<String>,
    pub invocation: parser::Invocation,
}

impl Ctx {
    pub fn repo_path(&self, rel: &str) -> String {
        self.repo.join(rel).to_string_lossy().into_owned()
    }
}

pub fn emit_error(
    json_mode: bool,
    code: i32,
    gate: Option<&str>,
    reason: &str,
    fix: Option<&str>,
    stderr: &mut dyn Write,
) -> i32 {
    if json_mode {
        let obj = if let Some(g) = gate {
            json!({
                "schema": "tatbot.cli-error/1",
                "code": code,
                "status": exit_name(code),
                "gate": g,
                "reason": reason,
                "fix": fix,
            })
        } else {
            json!({
                "schema": "tatbot.cli-error/1",
                "code": code,
                "status": exit_name(code),
                "reason": reason,
            })
        };
        let _ = writeln!(stderr, "{obj}");
    } else if let Some(g) = gate {
        let _ = writeln!(stderr, "tatbot: {} ({g}): {reason}", exit_name(code));
        if let Some(f) = fix {
            let _ = writeln!(stderr, "  {f}");
        }
    } else {
        let _ = writeln!(stderr, "tatbot: {reason}");
    }
    code
}

pub fn shell_join(tokens: &[String]) -> String {
    tokens
        .iter()
        .map(|t| nodes::shell_quote(t))
        .collect::<Vec<_>>()
        .join(" ")
}

type Launch = fn(&mut Command) -> io::Result<std::process::ExitStatus>;

/// Process entry point. Keep the backend on the launcher's PID so a supervisor
/// signalling the CLI reaches the running workflow, including an SSH hop.
pub fn run(args: &[String]) -> i32 {
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    #[cfg(unix)]
    let launch: Launch = |cmd| Err(std::os::unix::process::CommandExt::exec(cmd));
    #[cfg(not(unix))]
    let launch: Launch = Command::status;
    dispatch(args, None, &mut stdout, &mut stderr, launch)
}

/// Embedded callers retain their own process and wait for child commands.
pub fn run_with_io(
    args: &[String],
    repo: &Path,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    dispatch(args, Some(repo), stdout, stderr, Command::status)
}

fn dispatch(
    args: &[String],
    repo: Option<&Path>,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    launch: Launch,
) -> i32 {
    let parsed = match parser::parse_globals(args) {
        Ok(p) => p,
        Err(err) => {
            return emit_error(err.json, EXIT_USAGE, None, &err.message, None, stderr);
        }
    };

    if parsed.globals.version {
        if parsed.globals.json {
            let version = json!({"schema": "tatbot.version/1", "version": VERSION});
            let _ = writeln!(stdout, "{version}");
        } else {
            let _ = writeln!(stdout, "tatbot {VERSION}");
        }
        return EXIT_OK;
    }

    // An invalid override must never select a partial standalone registry.
    // Embedded callers supply their own checkout independently of the shell.
    let root;
    let repo = if let Some(repo) = repo {
        repo
    } else {
        root = repo_root();
        // Clear launcher-only default repo before spawning or execing any child process.
        unsafe { env::remove_var("TATBOT_CLI_LAUNCHER_REPO") };
        if parsed.noun.is_some()
            && !root.join("config").is_dir()
            && let Some(raw) = repo_override()
        {
            let reason = format!("TATBOT_REPO={} is not a tatbot checkout (no config/ inside)", raw.display());
            return emit_error(parsed.globals.json, EXIT_USAGE, None, &reason, None, stderr);
        }
        &root
    };

    if parsed.noun.is_none() {
        if parsed.globals.help {
            registry::print_root_usage(repo, parsed.globals.help_all, stdout);
            return EXIT_OK;
        }
        if parsed.globals.json {
            return emit_error(true, EXIT_USAGE, None, "a command is required; tatbot --help lists them", None, stderr);
        }
        registry::print_root_usage(repo, false, stderr);
        return EXIT_USAGE;
    }

    let noun = parsed.noun.as_deref().unwrap_or("");
    let all_nouns = registry::available_nouns(repo);
    if !all_nouns.iter().any(|n| n == noun) {
        let suggestion = registry::suggest_noun(repo, noun).unwrap_or_default();
        let msg = format!("unknown command '{noun}'{suggestion} — `tatbot --help` lists them");
        return emit_error(parsed.globals.json, EXIT_USAGE, None, &msg, None, stderr);
    }

    let (own, passthrough) = parser::split_dashdash(&parsed.rest);
    let pure_passthrough = registry::is_pure_passthrough(repo, noun);
    let wants_help = parsed.globals.help
        || parsed.globals.help_all
        || (!pure_passthrough && own.iter().any(|t| t == "-h" || t == "--help"));

    let resolved_verb = registry::resolve_verb(repo, noun, &own);
    if wants_help
        && (resolved_verb.is_none()
            || (resolved_verb.as_ref().is_some_and(|v| v.verb.is_empty())
                && registry::available_verbs(repo)
                    .iter()
                    .any(|v| v.noun == noun && !v.verb.is_empty())))
    {
        registry::print_noun_usage(repo, noun, parsed.globals.help_all, stdout);
        return EXIT_OK;
    }

    let Some(verb) = resolved_verb else {
        if own.is_empty() {
            let body = registry::missing_verb_help(repo, noun);
            let msg = format!("{noun} needs a verb:{body}");
            return emit_error(parsed.globals.json, EXIT_USAGE, None, &msg, None, stderr);
        }
        let msg = format!(
            "tatbot {noun}: invalid choice '{}' (run `tatbot {noun} --help`)",
            own[0]
        );
        return emit_error(parsed.globals.json, EXIT_USAGE, None, &msg, None, stderr);
    };

    #[cfg(tatbot_private_nouns)]
    if noun=="sim2" && !parsed.globals.explain && parsed.globals.on.as_ref().is_none_or(|on| on==&nodes::this_node(&nodes::load_nodes(repo))) {
        let query=own.first().or(passthrough.first()).map(String::as_str);
        if wants_help || matches!(query,None|Some("-h"|"--help"|"help")) || (query==Some("list") && !parsed.globals.dry_run) {
            let help = wants_help || query != Some("list");
            return private_workers::list_simulation(repo, &verb, !help && parsed.globals.json, help, stdout, stderr);
        }
    }
    if wants_help {
        // Leading help must never start a passthrough backend. A trailing
        // --help on a pure passthrough is still owned by the wrapped tool.
        if direct::owns(verb.noun) {
            let _ = write!(stdout, "{}", direct::command(&verb).render_long_help());
        } else {
            let _ = write!(stdout, "{}", command_help::render(repo, &verb));
        }
        return EXIT_OK;
    }

    let verb_tok_len = if verb.verb.is_empty() {
        0
    } else {
        verb.verb.split_whitespace().count()
    };
    let verb_args = if own.len() >= verb_tok_len {
        own[verb_tok_len..].to_vec()
    } else {
        Vec::new()
    };

    let nmap = nodes::load_nodes(repo);
    let node = nodes::this_node(&nmap);
    let mut ctx = Ctx {
        repo: repo.to_path_buf(),
        node,
        json: parsed.globals.json,
        dry_run: parsed.globals.dry_run,
        on: parsed.globals.on,
        ee_tool: parsed.globals.ee_tool,
        tool_source: None,
        explain: parsed.globals.explain,
        quiet: parsed.globals.quiet,
        verbose: parsed.globals.verbose,
        no_hop: parsed.globals.no_hop,
        argv: args.to_vec(),
        invocation: parsed.invocation,
    };

    if ctx.explain {
        registry::print_explain(&ctx, &verb, &nmap, stdout);
        return EXIT_OK;
    }

    // Reject overrides before any routing, including flags after the separator.
    if registry::is_motion_tier(verb.tier) {
        let bad = gates::estop_overrides(&verb, &parsed.rest);
        if !bad.is_empty() {
            return emit_error(
                ctx.json,
                EXIT_GATE_REFUSED,
                Some("estop_guard"),
                &format!("refusing E-stop override in a production launcher: {}", bad.join(" ")),
                Some("use the lower-level component command for an intentional hardware-free bench run"),
                stderr,
            );
        }
    }
    if !passthrough.is_empty() && verb.passthrough.is_none() {
        return emit_error(
            ctx.json,
            EXIT_USAGE,
            Some("args"),
            &format!("tatbot {}: this command has no passthrough arguments", verb.full_name()),
            None,
            stderr,
        );
    }

    if !direct::owns(verb.noun) && verb.passthrough_policy() != "remainder"
        && let Err((code, reason)) = options::parse_at(repo, &verb, &verb_args)
    {
        return emit_error(ctx.json, code, Some("args"), &reason, None, stderr);
    }

    // An SSH hop drops the caller's ROS target. Keep even invalid lane
    // selections local so the ROS backend can reject them before routing.
    let ros_target = verb.noun == "ros"
        && ["TATBOT_ROS_LANE", "TATBOT_ROS_NODE"].iter()
            .any(|key| env::var_os(key).is_some_and(|value| !value.is_empty()));
    if ros_target && ctx.on.as_ref().is_some_and(|node| node != &ctx.node) {
        return emit_error(
            ctx.json, EXIT_USAGE, Some("node"),
            "--on cannot forward TATBOT_ROS_LANE or TATBOT_ROS_NODE to another node",
            Some("run the ROS command without --on"), stderr,
        );
    }
    // ROS stages local inputs and chooses the stack itself. Hopping first
    // would resolve a drawing on the owner and discard local target settings.
    // Explicit routing constraints still require an owner check; only a
    // dry-run on an unconfigured checkout (absent/empty nodes.json) skips it
    // to match Python selfcheck planning on public clones.
    let check_ros_owner = !ros_target
        && (ctx.on.is_some() || (ctx.no_hop && (!nmap.is_empty() || !ctx.dry_run)))
        && matches!((verb.noun, verb.verb), ("ros", "draw" | "status"));
    let (verb_args, role) = if check_ros_owner {
        (verb_args, Some("ros".to_owned()))
    } else if verb.is_wrist_capture() {
        let args = match vision::capture_args(&verb_args) {
            Ok(args) => args,
            Err(msg) => return emit_error(ctx.json, EXIT_USAGE, Some("args"), &msg, None, stderr),
        };
        match vision::capture_owner(repo) {
            Ok(owner) => (args, Some(owner)),
            Err(msg) => return emit_error(ctx.json, EXIT_WRONG_NODE, Some("node"), &msg, None, stderr),
        }
    } else {
        (verb_args, if ros_target { None } else { verb.role.map(str::to_string) })
    };

    // 1. Routing & --on validation
    let mut resolved_hop = false;
    if (verb.auto_hop || check_ros_owner)
        && let Some(ref r) = role
    {
        match nodes::resolve_owner(&nmap, &verb, r, &ctx.node, ctx.on.as_deref()) {
            Ok(owner) => {
                if owner == ctx.node {
                    ctx.on = None;
                } else if ctx.no_hop {
                    return emit_error(
                        ctx.json,
                        EXIT_WRONG_NODE,
                        Some("node"),
                        &format!(
                            "{} requires role {r}; refusing a second hop from {}",
                            verb.full_name(),
                            ctx.node
                        ),
                        None,
                        stderr,
                    );
                } else {
                    resolved_hop = ctx.on.as_deref() != Some(owner.as_str());
                    ctx.on = Some(owner);
                }
            }
            Err((reason, fix)) => {
                return emit_error(
                    ctx.json,
                    EXIT_WRONG_NODE,
                    Some("node"),
                    &reason,
                    fix.as_deref(),
                    stderr,
                );
            }
        }
    }

    if let Some(target_node) = ctx.on.clone() {
        let env_tool = env::var("TATBOT_EE_TOOL").ok().filter(|s| !s.is_empty());
        let readonly_draw = ros_plans::is_readonly_draw(&ctx.repo, &verb, &verb_args);
        if verb.needs_tool
            && !readonly_draw
            && (ctx.ee_tool.is_some() || env_tool.is_some())
            && !gates::known_tools(&ctx.repo).is_empty()
            && let Err(err) = gates::resolve_tool(&ctx.repo, ctx.ee_tool.as_deref())
        {
            return emit_error(
                ctx.json,
                EXIT_GATE_REFUSED,
                Some("ee_tool"),
                &err,
                Some(gates::FLAG_HINT),
                stderr,
            );
        }
        if !nmap.contains_key(&target_node) {
            let known: Vec<&str> = nmap.keys().map(String::as_str).collect();
            return emit_error(
                ctx.json,
                EXIT_USAGE,
                None,
                &format!("unknown node '{target_node}' (known: {})", known.join(", ")),
                None,
                stderr,
            );
        }
        if let Some(ref r) = role
            && !nodes::roles_of(&nmap, &target_node).iter().any(|x| x == r)
        {
            return emit_error(
                ctx.json,
                EXIT_WRONG_NODE,
                Some("node"),
                &format!("{target_node} does not own required role {r}"),
                None,
                stderr,
            );
        }
        if target_node == ctx.node {
            ctx.on = None;
        }
    }

    // 2. Remote hop (plan or exec)
    if let Some(target_node) = ctx.on.clone() {
        return handle_hop(
            &mut ctx,
            &verb,
            &verb_args,
            &nmap,
            role.as_deref(),
            &target_node,
            resolved_hop,
            launch,
            stdout,
            stderr,
        );
    }

    // 3. Local role check
    if let Some(ref r) = role
        && !nodes::roles_of(&nmap, &ctx.node).iter().any(|x| x == r)
    {
        if ctx.no_hop {
            if !ctx.json {
                let _ = writeln!(
                    stderr,
                    "tatbot: warning: {} lacks role {r} (continuing: --no-hop)",
                    ctx.node
                );
            }
        } else {
            let cands = nodes::nodes_with(&nmap, r);
            let hint = if let Some(first) = cands.first() {
                format!("tatbot --on {first} {}", shell_join(&ctx.argv))
            } else {
                "no node in config/nodes.json has that role".to_string()
            };
            let have = nodes::roles_of(&nmap, &ctx.node);
            let have_str = if have.is_empty() {
                "no roles".to_string()
            } else {
                have.join(", ")
            };
            return emit_error(
                ctx.json,
                EXIT_WRONG_NODE,
                Some("node"),
                &format!(
                    "{} needs role \"{r}\" — this node ({}) has [{have_str}]",
                    verb.full_name(),
                    ctx.node
                ),
                Some(&hint),
                stderr,
            );
        }
    }

    // 4. Local safety gates (rig sleep, hardware profile, tool selection, JSON output capability)
    let mut profile_env = std::collections::BTreeMap::new();
    // A JSON error must be a single object. Flush any advisory notes only
    // after the gates and planner have both accepted the invocation.
    let mut notes = Vec::new();
    if let Some(stop) = run_local_gates(
        &mut ctx,
        &verb,
        &verb_args,
        role.as_deref(),
        &mut profile_env,
        &mut notes,
        stderr,
    ) {
        return stop;
    }

    // 5. Build plan (or execute native)
    let mut plan = match verbs::build_plan(&ctx, &verb, &verb_args, &passthrough, &nmap) {
        Ok(p) => p,
        Err((code, msg)) => {
            #[cfg(tatbot_private_nouns)]
            if noun == "sim2" {
                return private_workers::error(ctx.json,code,&msg,stderr);
            }
            return emit_error(ctx.json, code, (code==EXIT_USAGE).then_some("args"), &msg, None, stderr);
        }
    };

    plan.env.extend(profile_env);
    plan.env.entry("TATBOT_VIA_CLI".into()).or_insert_with(|| "1".into());
    plan.env.entry("TATBOT_NODE".into()).or_insert_with(|| ctx.node.clone());
    // A fitted ROS tool is an observation, never an environment override.
    if let Some(tool) = &ctx.ee_tool
        && !(verb.noun == "ros" && ctx.tool_source.as_deref() == Some("configured"))
    {
        plan.env.entry("TATBOT_EE_TOOL".into()).or_insert_with(|| tool.clone());
    }
    if ctx.dry_run {
        registry::print_plan(&ctx, &verb, &plan, None, role.as_deref(), &nmap, stdout);
        let _ = stderr.write_all(&notes);
        return EXIT_OK;
    }

    if plan.kind == "native" {
        if verb.noun == "ros" && verb.verb != "compile" {
            return ros_runtime::execute(&ctx, &verb, &verb_args, &plan.env, launch, stdout, stderr);
        }
        return verbs::exec_native(&ctx, &verb, &verb_args, &passthrough, &nmap, stdout, stderr);
    }

    launch_plan(ctx.json, plan, launch, stderr)
}

fn launch_plan(json: bool, plan: registry::Plan, launch: Launch, stderr: &mut dyn Write) -> i32 {
    let Some((program, args)) = plan.argv.split_first() else {
        return emit_error(json, EXIT_TOOL_FAILED, None, "empty exec plan argv", None, stderr);
    };
    let mut cmd = Command::new(program);
    cmd.args(args).envs(plan.env);
    if let Some(cwd) = plan.cwd {
        cmd.current_dir(cwd);
    }
    match launch(&mut cmd) {
        Ok(status) => status.code().unwrap_or(EXIT_TOOL_FAILED),
        Err(err) => emit_error(
            json,
            EXIT_TOOL_FAILED,
            None,
            &format!("failed to exec {program}: {err}"),
            None,
            stderr,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_hop(
    ctx: &mut Ctx,
    verb: &registry::Verb,
    verb_args: &[String],
    nmap: &nodes::NodeMap,
    role: Option<&str>,
    target_node: &str,
    resolved: bool,
    launch: Launch,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    if let Some(rec) = nmap.get(target_node)
        && rec.checkout_explicit_null
    {
        return emit_error(
            ctx.json,
            EXIT_USAGE,
            Some("node"),
            &format!("{target_node} has no git checkout to run in"),
            rec.note.as_deref(),
            stderr,
        );
    }
    if nodes::ssh_target(nmap, target_node).is_none() {
        return emit_error(
            ctx.json,
            EXIT_WRONG_NODE,
            Some("node"),
            &format!("{target_node} has no configured transport address"),
            None,
            stderr,
        );
    }

    let mut remote_argv: Vec<String> = ctx
        .invocation
        .remote_tokens()
        .into_iter()
        .map(|a| nodes::home_relative(&a))
        .collect();
    let mut notes = vec![format!(
        "remote exit code is returned as-is; run ids carry the node ({target_node})"
    )];
    let carried = env::var("TATBOT_EE_TOOL").ok().filter(|s| !s.is_empty());
    let needs_tool = verb.needs_tool && !ros_plans::is_readonly_draw(&ctx.repo, verb, verb_args);
    if ctx.ee_tool.is_some() {
        ctx.tool_source = Some("flag".to_string());
    } else if needs_tool {
        if let Some(tool) = carried {
            remote_argv.splice(0..0, ["--ee-tool".to_string(), tool.clone()]);
            ctx.ee_tool = Some(tool.clone());
            ctx.tool_source = Some("environment".to_string());
            notes.push(format!(
                "TATBOT_EE_TOOL={tool} is carried over as an explicit --ee-tool"
            ));
        } else {
            notes.push(format!(
                "no tool stated: {target_node} resolves its own configured fitted tool"
            ));
        }
    }
    if verb.sync {
        notes.push(format!(
            "the {target_node} checkout is fast-forwarded to origin/main first"
        ));
    }
    let tty = verb.tty || registry::is_motion_tier(verb.tier);
    let hop_argv = match nodes::hop_argv(nmap, target_node, &remote_argv, tty, verb.sync) {
        Ok(v) => v,
        Err(msg) => return emit_error(ctx.json, EXIT_WRONG_NODE, Some("node"), &msg, None, stderr),
    };
    let plan = registry::Plan {
        kind: "exec".to_string(),
        argv: hop_argv,
        cwd: None,
        env: Default::default(),
        notes,
    };

    if ctx.dry_run {
        registry::print_plan(ctx, verb, &plan, Some(target_node), role, nmap, stdout);
        return EXIT_OK;
    }
    if ctx.json && verbs::effective_output_at(&ctx.repo, verb, verb_args) == "text" {
        return emit_error(
            ctx.json,
            EXIT_USAGE,
            Some("output"),
            &format!(
                "{} has text-only execution; use --dry-run --json",
                verb.full_name()
            ),
            None,
            stderr,
        );
    }
    if resolved && !ctx.quiet && !ctx.json {
        let r_name = role.or(verb.role).unwrap_or("configured");
        let _ = writeln!(
            stderr,
            "tatbot: {} runs on the {r_name} owner ({target_node})",
            verb.full_name()
        );
    }
    launch_plan(ctx.json, plan, launch, stderr)
}

fn motion_active(verb: &registry::Verb, effects: &[String]) -> bool {
    if !registry::is_motion_tier(verb.tier) {
        return false;
    }
    if verb.noun == "ros"
        && env::var("TATBOT_ROS_LANE")
            .ok()
            .is_some_and(|v| !v.is_empty())
    {
        return false;
    }
    effects.iter().any(|e| e == "autonomous_motion")
}

fn run_local_gates(
    ctx: &mut Ctx,
    verb: &registry::Verb,
    verb_args: &[String],
    role: Option<&str>,
    profile_env: &mut std::collections::BTreeMap<String, String>,
    notes: &mut Vec<u8>,
    stderr: &mut dyn Write,
) -> Option<i32> {
    let (mut effects, _) = registry::operation_metadata(verb, role, false, None);
    if verb.noun == "ros" {
        ros_plans::refine_effects(ctx, verb, &mut effects);
    }
    let motion = motion_active(verb, &effects);
    let diagnostic = verb.verb == "status"
        && verb.tier == "offline"
        && effects
            .iter()
            .all(|e| matches!(e.as_str(), "read_files" | "network" | "remote_exec"));

    // Rig sleep gate
    let sleeping_role = role.is_some_and(|r| r == "overhead-depth" || r == "track");
    if verb.noun != "rig"
        && (motion || (sleeping_role && !diagnostic))
        && let Some(asleep) = gates::rig_asleep()
    {
        let why = format!(
            "the rig is asleep since {} (rig sleep {} from {})",
            asleep.since, asleep.run_id, asleep.by
        );
        if !ctx.dry_run {
            return Some(emit_error(
                ctx.json,
                EXIT_HW_UNREACHABLE,
                Some("rig"),
                &why,
                Some("tatbot rig wake"),
                stderr,
            ));
        }
        let _ = writeln!(notes, "tatbot: dry-run note (rig gate would refuse): {why}");
    }

    // Motion requires a complete hardware profile.
    if motion {
        let checked = profiles::load_profile(&ctx.repo, None).and_then(|profile| {
            let errs = profiles::hardware_errors(&ctx.repo, &profile);
            if errs.is_empty() {
                Ok(profiles::env_exports(&profile))
            } else {
                Err(format!(
                    "profile '{}' cannot drive hardware: {}",
                    profile.name,
                    errs.join("; ")
                ))
            }
        });
        match checked {
            Ok(exports) => profile_env.extend(exports),
            Err(why) if ctx.dry_run => {
                let _ = writeln!(notes, "tatbot: dry-run note (profile gate would refuse): {why}");
            }
            Err(why) => {
                return Some(emit_error(
                    ctx.json, EXIT_GATE_REFUSED, Some("profile"), &why, None, stderr,
                ));
            }
        }
    }

    // Tool selection gate
    if verb.needs_tool && !ros_plans::is_readonly_draw(&ctx.repo, verb, verb_args) {
        match gates::resolve_tool(&ctx.repo, ctx.ee_tool.as_deref()) {
            Ok((tool, source)) => {
                ctx.ee_tool = Some(tool);
                ctx.tool_source = Some(source);
            }
            Err(err) => {
                return Some(emit_error(
                    ctx.json,
                    EXIT_GATE_REFUSED,
                    Some("ee_tool"),
                    &err,
                    Some(gates::FLAG_HINT),
                    stderr,
                ));
            }
        }
    } else if ctx.ee_tool.is_some() {
        ctx.tool_source = Some("flag".to_string());
    }

    // Text-only refusal under global --json
    if ctx.json && !ctx.dry_run && verbs::effective_output_at(&ctx.repo, verb, verb_args) == "text" {
        return Some(emit_error(
            ctx.json,
            EXIT_USAGE,
            Some("output"),
            &format!(
                "{} executes a text-only tool; JSON execution is unsupported",
                verb.full_name()
            ),
            Some("use --dry-run --json or --explain --json, or run without global --json"),
            stderr,
        ));
    }
    None
}

pub fn json_pretty(v: &Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_else(|_| "{}".to_string())
}
