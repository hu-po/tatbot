//! Direct backend invocations. Command operands always travel as argv entries.
use crate::{
    Ctx, EXIT_USAGE,
    nodes::NodeMap,
    registry::{Plan, Verb},
};
use serde_json::Value;
use std::path::PathBuf;
pub(crate) type Result = std::result::Result<Plan, (i32, String)>;

pub(crate) fn words(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_owned).collect()
}
pub(crate) fn scalar(v: &Value) -> String {
    v.as_str().map_or_else(|| v.to_string(), str::to_owned)
}
pub(crate) fn append(argv: &mut Vec<String>, v: &Value) {
    if let Some(items) = v.as_array() {
        argv.extend(items.iter().map(scalar));
    } else if !v.is_null() {
        argv.push(scalar(v));
    }
}

// Use explicit forwarding order. A worker may require a positional, a
// repeatable option or a fixed tuple, independently of help order.
pub(crate) fn forward(argv: &mut Vec<String>, ns: &Value, spec: &str) {
    for token in spec.split_whitespace() {
        let key = token.trim_start_matches(['@', '+']).replace('-', "_");
        let v = &ns[&key];
        if v.is_null() || v == false || v == "" || v.as_array().is_some_and(Vec::is_empty) {
            continue;
        }
        if token.starts_with('@') {
            append(argv, v);
            continue;
        }
        let flag = format!("--{}", token.trim_start_matches('+'));
        if token.starts_with('+') {
            for item in v.as_array().unwrap() {
                argv.push(flag.clone());
                append(argv, item);
            }
        } else {
            argv.push(flag);
            if v != true {
                append(argv, v);
            }
        }
    }
}

pub(crate) fn finish(mut argv: Vec<String>, rest: &[String], notes: Vec<String>) -> Result {
    argv.extend_from_slice(rest);
    Ok(Plan {
        kind: "exec".into(),
        argv,
        cwd: None,
        env: Default::default(),
        notes,
    })
}

pub(crate) fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
}

pub(crate) fn build(
    ctx: &Ctx,
    verb: &Verb,
    args: &[String],
    rest: &[String],
    nmap: &NodeMap,
) -> Result {
    let ns = if verb.passthrough_policy() == "remainder" {
        Value::Null
    } else {
        crate::options::parse_at(&ctx.repo, verb, args)?
    };
    let name = verb.verb;
    let mut a = Vec::new();
    let mut notes = vec![];
    let worker = || ctx.repo_path(verb.wraps[0]);
    match (verb.noun, name) {
        ("vision", "snapshot") => {
            a.extend(["python3".into(), worker()]);
            forward(&mut a, &ns, "camera max-width quality timeout out");
            if ctx.json {
                a.push("--json".into());
            }
        }
        ("vision", "depth compare") => {
            a = words("uv run --no-project --with numpy python");
            a.push(worker());
            forward(&mut a, &ns, "capture settings ground-truth");
        }
        ("vision", "tags print") => {
            a = words(
                "uv run --no-project --with opencv-python-headless==5.0.0.93 --with numpy==2.5.3 --with Pillow==13.0.0 python",
            );
            a.push(worker());
            notes.push("renders with a throwaway uv env (opencv-python-headless, Pillow): first run downloads it".into());
        }
        ("vision", "tags export") => {
            let raw = std::env::var("TATBOT_VISION_PYTHON")
                .unwrap_or_else(|_| "~/.venvs/tatbot-vision/bin/python".into());
            let path = raw
                .strip_prefix("~/")
                .map_or_else(|| PathBuf::from(&raw), |s| home().join(s));
            a.push(if path.is_file() {
                path.to_string_lossy().into_owned()
            } else {
                "python3".into()
            });
            a.push(worker());
        }
        ("vision", "deploy") => {
            a.push(worker());
            forward(&mut a, &ns, "@target");
        }
        ("vision", "track-target") => {
            outside_checkout(ctx, &ns["output"])?;
            let inv_path = ctx.repo.join("config/fiducials.json");
            let inventory: Value = if inv_path.is_file() {
                let data = std::fs::read_to_string(&inv_path)
                    .map_err(|e| (EXIT_USAGE, e.to_string()))?;
                serde_json::from_str(&data).map_err(|e| (EXIT_USAGE, e.to_string()))?
            } else {
                Value::Object(Default::default())
            };
            if inventory["targets"][scalar(&ns["target"])]["role"] == "rigid_ee" {
                return Err((
                    EXIT_USAGE,
                    "track-target requires an independent material target".into(),
                ));
            }
            a.push(worker());
            forward(&mut a, &ns, "target");
            a.extend([
                "--wrist-layout".into(),
                scalar(&ns["layout"]),
                "--inventory".into(),
                ctx.repo_path("config/fiducials.json"),
            ]);
            forward(&mut a, &ns, "calibration connect socket");
            a.extend(["--node".into(), ctx.node.clone()]);
            forward(&mut a, &ns, "output");
            a.push("--temporal-initializers".into());
        }
        ("mcp", _) => return mcp(ctx, name, &ns, rest),
        ("body", "pose-synth") => {
            a = words("uv run --project");
            a.push(ctx.repo_path("python/tatbot_sim2"));
            a.extend(words("--extra viz python3"));
            a.push(ctx.repo_path("scripts/pose_synth.py"));
            forward(
                &mut a,
                &ns,
                "view target provider max-rounds spacing-m model agent-cmd poses no-exposure no-backtrack out",
            );
            if ctx.json {
                a.push("--json".into());
            }
        }
        ("body", "gown") => {
            a = words("uv run --locked --project");
            a.extend([
                ctx.repo_path("python/tatbot_sim2"),
                "python".into(),
                ctx.repo_path("python/tatbot_sim2/bake_env/bake_gowns.py"),
            ]);
            forward(&mut a, &ns, "+body +pose again pictures jobs");
        }
        ("track", _) => return track(ctx, verb, &ns),
        ("inkmap" | "inkgen", _) => {
            let space = scalar(&ns["space"]);
            match name {
                "ctl" => {
                    a.push(worker());
                    if !matches!(
                        rest.first().or(args.first()).map(String::as_str),
                        Some("start" | "stop" | "status" | "logs")
                    ) {
                        return Err((
                            EXIT_USAGE,
                            "inkgen ctl requires start, stop, status or logs".into(),
                        ));
                    }
                    if rest.first().or(args.first()).is_some_and(|v| v == "start") {
                        notes.push("stops itself after 15 idle minutes; `-- start --idle-minutes 0` keeps it up".into());
                    }
                    a.extend_from_slice(args);
                }
                "serve" => {
                    a.push(worker());
                    forward(&mut a, &ns, "port model");
                    notes.push("foreground; prefer `tatbot inkgen ctl -- start` for a generator that outlives the terminal".into());
                }
                "deploy" => {
                    a.push(worker());
                    forward(&mut a, &ns, "space no-build prepare-dir artifact-dir");
                    if ctx.dry_run {
                        a.push("--dry-run".into());
                    }
                    notes.push(if verb.noun=="inkmap"{format!("target: Hugging Face Space {space} (https://huggingface.co/spaces/{space})")}
                        else if !ns["prepare_dir"].is_null(){"prepares a candidate for review; nothing is uploaded".into()}
                        else{format!("target: Hugging Face Space {space}")});
                }
                "status" => {
                    let hosted = "https://hu-po-inkgen.hf.space";
                    let url = if ns["space"] == true {
                        hosted.into()
                    } else if let Some(u) = ns["url"].as_str() {
                        u.into()
                    } else if crate::nodes::roles_of(nmap, &ctx.node)
                        .iter()
                        .any(|r| r == "inkgen")
                    {
                        "http://127.0.0.1:8600".into()
                    } else {
                        crate::nodes::nodes_with(nmap, "inkgen")
                            .first()
                            .and_then(|n| nmap[n].ssh.as_ref())
                            .and_then(|s| s.rsplit('@').next())
                            .map_or_else(|| hosted.into(), |s| format!("http://{s}:8600"))
                    };
                    a = words("curl -fsS --max-time 30");
                    a.push(format!("{}/api/health", url.trim_end_matches('/')));
                    notes.push(format!("read-only GET {url}/api/health"));
                }
                _ => return Err((EXIT_USAGE, verb.full_name())),
            }
        }
        _ => return Err((EXIT_USAGE, verb.full_name())),
    }
    if verb.passthrough_policy() == "remainder" && name != "ctl" {
        a.extend_from_slice(args);
    }
    finish(a, rest, notes)
}

fn mcp(ctx: &Ctx, name: &str, ns: &Value, rest: &[String]) -> Result {
    let mut a = vec![name.into()];
    if matches!(name, "ui" | "serve") {
        if !ns["sim_context"].is_null() && ns["profile"] != "sim" {
            return Err((EXIT_USAGE, "--sim-context requires --profile sim".into()));
        }
        if ns["profile"] == "sim" && ns["backend"] == "real" {
            return Err((
                EXIT_USAGE,
                "profile 'sim' is forbidden on backend 'real'".into(),
            ));
        }
    }
    let order = match name {
        "serve" => "transport host port profile backend approval sim-mode sim-node station-dir",
        "eval" => {
            "reps seed prepare-sweeps render-scans sim2-scans sim2-site sim2-body pose-records +phantom-report +adapter +suite +case out"
        }
        "ui" => {
            "host port mcp-port model-url model stt-model tts-voice profile backend approval sim-mode mcp-url stt-url tts-url vision no-turn-guard sim-context sim-node station-dir"
        }
        _ => "profile",
    };
    forward(&mut a, ns, order);
    if matches!(name, "schema" | "eval") && ctx.json {
        a.push("--json".into());
    }
    a.extend_from_slice(rest);
    let uv = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .chain([home().join(".local/bin")])
        .map(|p| p.join("uv"))
        .find(|p| p.is_file())
        .unwrap_or_else(|| "uv".into());
    let mut argv = vec![
        uv.to_string_lossy().into_owned(),
        "run".into(),
        "--locked".into(),
    ];
    if name == "eval" && a.iter().any(|s| s == "--phantom-report" || s == "phantom") {
        argv.extend(words("--extra phantom"));
    }
    argv.extend(["--project".into(), ctx.repo_path("python/tatbot_mcp")]);
    argv.extend(words("python -m tatbot_mcp --repo"));
    argv.push(ctx.repo.to_string_lossy().into_owned());
    let mut p = finish(argv, &a, vec![])?;
    p.cwd = Some(ctx.repo.clone());
    Ok(p)
}

fn track(ctx: &Ctx, verb: &Verb, ns: &Value) -> Result {
    let name = verb.verb;
    let worker = ctx.repo_path(verb.wraps[0]);
    outside_checkout(ctx, &ns["out"])?;
    let mut a = vec![];
    let spec = match name {
        "replay" => {
            "@runs out seed surface site contact tool cache-dir device +run-context no-dense fp16 hide-print"
        }
        _ => "@burst out model-dir surface site contact roi",
    };
    forward(&mut a, ns, spec);
    if let Some(py) = ns["python"].as_str() {
        return finish(vec![py.into(), worker], &a, vec![]);
    }
    let mut argv = words("uv run --no-project --python 3.12");
    let mut notes = vec![];
    if name == "overhead-replay" {
        argv.extend([
            "--with-requirements".into(),
            ctx.repo_path("scripts/vision/requirements-head.txt"),
        ]);
        argv.extend(words("--with pyyaml"));
    } else {
        if ns["no_dense"] == true {
            argv.extend(words(
                "--with numpy==2.5.3 --with opencv-python-headless==5.0.0.93 --with pyyaml==6.0.3",
            ));
            notes.push(
                "--no-dense runs with numpy, OpenCV and PyYAML only (no torch or kornia)".into(),
            );
        } else {
            argv.extend(words(
                "--find-links https://download.pytorch.org/whl/cpu/torch/ --with-requirements",
            ));
            argv.push(ctx.repo_path("scripts/vision/requirements-track-replay.txt"));
            notes.push("uses optional hash-pinned replay group (scripts/vision/requirements-track-replay.txt); first dense run fetches digest-verified LoFTR outdoor weights into the cache".into());
        }
    }
    argv.extend(["python".into(), worker]);
    finish(argv, &a, notes)
}

fn outside_checkout(ctx: &Ctx, path: &Value) -> std::result::Result<(), (i32, String)> {
    let mut out = std::path::absolute(scalar(path)).map_err(|e| (EXIT_USAGE, e.to_string()))?;
    while !out.exists() && out.pop() {}
    if out
        .canonicalize()
        .is_ok_and(|p| p.starts_with(ctx.repo.canonicalize().unwrap_or_else(|_| ctx.repo.clone())))
    {
        return Err((EXIT_USAGE, "--out must be outside the checkout".into()));
    }
    Ok(())
}
