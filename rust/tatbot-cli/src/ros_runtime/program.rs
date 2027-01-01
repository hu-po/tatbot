//! Keep the execution contract and geometry transforms shared with the
//! session. Rust owns option compatibility, compilation, staging and output.
use super::{
    Failure, Result, Runner,
    program_contract::{self, Transform},
};
use crate::{EXIT_TOOL_FAILED, EXIT_USAGE, gates, ink, ros_plans::general, shell_join};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const ARTWORK_SCHEMA: &str = "tatbot.inkmap-artwork/2";
const ARTWORK_FIELDS: &[&str] = &[
    "schema",
    "content_sha256",
    "name",
    "source_sha256",
    "source",
    "conversion",
    "program",
];

fn error(e: impl std::fmt::Display) -> Failure {
    (EXIT_TOOL_FAILED, e.to_string())
}
fn usage(s: impl Into<String>) -> Failure {
    (EXIT_USAGE, s.into())
}

fn millimetres(ns: &Value, key: &str) -> Result<Option<f64>> {
    if ns[key].is_null() {
        return Ok(None);
    }
    ns[key]
        .as_f64()
        .or_else(|| ns[key].as_str()?.trim().parse::<f64>().ok())
        .filter(|n| n.is_finite())
        .map(Some)
        .ok_or_else(|| {
            usage(format!(
                "--{} must be a finite number",
                key.replace('_', "-")
            ))
        })
}

fn validate(ns: &Value) -> Result<()> {
    if ns["program"].as_str().is_none_or(|s| s.is_empty()) {
        return Err(usage("draw needs a program (or --progress)"));
    }
    if ns["rehearse"] == true {
        if ns["inspect"] == true {
            return Err(usage(
                "--inspect cannot be combined with --rehearse: a rehearsal runs with no inspection",
            ));
        }
        if ns["depth_hold"] == true {
            return Err(usage(
                "--depth-hold takes the depth where the pen meets the skin: a rehearsal's never does",
            ));
        }
    } else {
        if !ns["standoff_mm"].is_null() {
            return Err(usage(
                "--standoff-mm is a rehearsal's height: add --rehearse",
            ));
        }
        if !ns["dry_dips"].is_null() || ns["real_dips"] == true {
            return Err(usage(
                "--dry-dips and --real-dips dip a rehearsal: add --rehearse",
            ));
        }
    }
    if ns["resume"].as_str().is_some_and(|s| !s.is_empty()) {
        if !ns["trim_mm"].is_null() {
            return Err(usage(
                "--trim-mm starts a new run: a resume keeps its ledger's trim",
            ));
        }
        for key in [
            "depth_hold",
            "rinse_first",
            "ends",
            "pace",
            "works_on",
            "site",
        ] {
            if ns[key] == true || ns[key].as_str().is_some_and(|s| !s.is_empty()) {
                return Err(usage(format!(
                    "--{} starts a new run: a resume draws its program as it was sent",
                    key.replace('_', "-")
                )));
            }
        }
    }
    Ok(())
}

fn contract_bytes(path: &Path, bytes: &[u8], transforms: &[Transform]) -> Result<Value> {
    program_contract::prepare(bytes, transforms)
        .map_err(|msg| usage(format!("{}: {msg}", path.display())))
}

fn stage_program(r: &Runner, data: &[u8]) -> Result<PathBuf> {
    let staged = r
        .log
        .as_ref()
        .ok_or_else(|| error("no draw run log"))?
        .dir
        .join("program.json");
    if let Err(err) = fs::write(&staged, data) {
        let _ = fs::remove_file(&staged);
        return Err(error(err));
    }
    Ok(staged)
}

fn compile(r: &mut Runner, source: &Path, ns: &Value) -> Result<PathBuf> {
    let dest = if let Some(log) = &r.log {
        log.dir.join("compiled")
    } else {
        PathBuf::from("<a new temporary directory>")
    };
    let mut args = vec![
        source.display().to_string(),
        "-o".into(),
        dest.display().to_string(),
    ];
    for key in ["speed", "site", "constellation"] {
        if let Some(s) = ns[key].as_str().filter(|s| !s.is_empty()) {
            args.extend([format!("--{key}"), s.into()])
        }
    }
    for key in ["at", "width"] {
        if let Some(s) = ns[key].as_str().filter(|s| !s.is_empty()) {
            args.push(format!("--{key}={s}"))
        }
    }
    let mut ctx = r.ctx.clone();
    if ctx.tool_source.as_deref() == Some("configured") {
        ctx.ee_tool = None
    }
    let plan = crate::artwork::plan(&ctx, &args)?;
    r.say(&format!(
        "# {} is not a tatbot-program: compiling it first",
        source.file_name().unwrap().to_string_lossy()
    ));
    r.announce("compile", &plan.argv);
    if !r.ctx.dry_run {
        fs::create_dir(&dest).map_err(error)?;
        let result = Command::new(&plan.argv[0])
            .args(&plan.argv[1..])
            .envs(r.env)
            .envs(plan.env)
            .stdin(Stdio::null())
            .output()
            .map_err(error)?;
        for bytes in [&result.stdout, &result.stderr] {
            for line in String::from_utf8_lossy(bytes).lines() {
                r.say(line)
            }
        }
        if !result.status.success() {
            let code = result.status.code().unwrap_or(1);
            return Err((
                code,
                format!("{} failed (exit {code})", shell_join(&plan.argv)),
            ));
        }
    }
    Ok(dest.join("program.json"))
}

fn rehearsal(r: &Runner, ns: &Value) -> Result<(Transform, String, String)> {
    let height = millimetres(ns, "standoff_mm")?;
    let at = height
        .map(|h| format!("{} mm", general(h)))
        .unwrap_or_else(|| "motion.yaml's pen.hover height".into());
    let real = ns["real_dips"] == true;
    let (slot, phrase) = if let Some(cap) = ns["dry_dips"].as_str() {
        if real {
            return Err(usage("--dry-dips or --real-dips, not both"));
        }
        let aliases = ink::cap_aliases(&r.ctx.repo).map_err(usage)?;
        let upper = cap.to_uppercase();
        let slot = aliases.get(&upper).map(String::as_str).unwrap_or(cap);
        if !aliases.values().any(|v| v == slot) {
            return Err(usage(format!(
                "--dry-dips {cap}: a cap, one of {}",
                aliases.keys().cloned().collect::<Vec<_>>().join(", ")
            )));
        }
        (
            Some(slot.to_owned()),
            format!("its dips dry, to {upper}'s hover and back, not into it"),
        )
    } else {
        (
            None,
            if real {
                "its dips and rinses into their own caps"
            } else {
                "no dips"
            }
            .into(),
        )
    };
    Ok((
        Transform::Rehearse {
            height_m: height.map(|h| h / 1000.),
            dip_slot: slot,
            real_dips: real,
        },
        at,
        phrase,
    ))
}

fn count(doc: &Value, key: &str) -> usize {
    doc["ops"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|row| row["op"] == key)
        .count()
}

/// Convert a CLI millimetre trim argument to metres, canonicalizing `-0.0`
/// (including negative subnormals whose `/ 1000.0` underflows to `-0.0`) to
/// `+0.0` so staged program JSON never emits a noncanonical negative zero.
fn trim_from_mm(mm: f64) -> (f64, f64) {
    let trim_m = mm / 1000.;
    if trim_m == 0.0 {
        (0.0, 0.0)
    } else {
        (mm, trim_m)
    }
}

fn options(r: &mut Runner, ns: &Value, doc: &Value) -> Result<Vec<Transform>> {
    let mut steps = vec![];
    if ns["rehearse"] == true {
        let (step, at, phrase) = rehearsal(r, ns)?;
        if doc.is_null() {
            r.say(&format!(
                "# rehearse: the compiled program in the air at {at}, a needle's machine running over its strokes, {phrase}"
            ))
        } else {
            let desc = if phrase == "no dips" {
                format!("{} dip(s) left out", count(doc, "dip"))
            } else {
                phrase
            };
            r.say(&format!(
                "# rehearse: {} strokes in the air at {at}, a needle's machine running over them, {desc}, no inspection",
                count(doc, "stroke")
            ))
        }
        steps.push(step)
    }
    if let Some(mm) = millimetres(ns, "trim_mm")? {
        let (mm, trim_m) = trim_from_mm(mm);
        r.say(&format!(
            "# the run starts its cartridge at a pen trim of {mm:+.2} mm"
        ));
        steps.push(Transform::TrimM(trim_m))
    }
    for (key, line, step) in [
        (
            "depth_hold",
            "# the run starts at a depth hold: Fn+S lowers the pen to the skin, Fn+E takes it",
            Transform::DepthHold,
        ),
        (
            "rinse_first",
            "# the run rinses its cartridge before its first ink",
            Transform::RinseFirst,
        ),
    ] {
        if ns[key] == true {
            r.say(line);
            steps.push(step)
        }
    }
    for key in ["ends", "pace", "works_on", "site"] {
        let Some(s) = ns[key].as_str().map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        let (text, step) = match key {
            "ends" => (
                format!("# the run draws its stroke ends {s} (over motion.yaml draw.ends)"),
                Transform::Ends(s.to_owned()),
            ),
            "pace" => (
                format!("# the run uses pace preset {s}"),
                Transform::Pace(s.to_owned()),
            ),
            "works_on" => (
                format!(
                    "# the run works on a {s}{}",
                    if s == "practice" {
                        " part: the body tracker is not read"
                    } else {
                        ""
                    }
                ),
                Transform::WorksOn(s.to_owned()),
            ),
            _ if doc["placement"]["site"] == s => continue,
            _ => (
                format!("# the run records placement.site={s}"),
                Transform::Site(s.to_owned()),
            ),
        };
        r.say(&text);
        steps.push(step)
    }
    Ok(steps)
}

/// Whether `doc` matches the exact top-level `tatbot.inkmap-artwork/2`
/// envelope (`tatbot_contracts.artwork.FIELDS`), excluding compiled program
/// fields like `format`, `ops`, or `resources`.
fn is_acquired_artwork(doc: &Value) -> bool {
    let Some(obj) = doc.as_object() else {
        return false;
    };
    obj.get("schema").and_then(Value::as_str) == Some(ARTWORK_SCHEMA)
        && obj.len() == ARTWORK_FIELDS.len()
        && ARTWORK_FIELDS.iter().all(|key| obj.contains_key(*key))
        && obj["source"].is_object()
        && obj["conversion"].is_object()
        && obj["program"].is_object()
}

pub(super) fn prepare(r: &mut Runner, ns: &Value, arm: &str) -> Result<(PathBuf, Option<String>)> {
    validate(ns)?;
    let mut file = gates::expand_tilde(ns["program"].as_str().unwrap());
    if !file.is_file() {
        return Err(usage(format!("no such file: {}", file.display())));
    }
    // Single read for compiled inputs: admission, arm/option checks, transforms,
    // and staging all operate on this exact byte snapshot.
    let mut bytes = fs::read(&file).map_err(error)?;
    let mut doc = contract_bytes(&file, &bytes, &[])?;
    let mut compiled_artwork = false;
    if doc["format"] == "tatbot-program" {
        if ["at", "width", "speed", "constellation"]
            .iter()
            .any(|k| ns[*k].as_str().is_some_and(|s| !s.is_empty()))
        {
            return Err(usage(
                "--at, --width, --speed and --constellation apply to acquired artwork, not a compiled program",
            ));
        }
    } else if is_acquired_artwork(&doc) {
        compiled_artwork = true;
        // Intentional artwork compilation: tatbot_ink reads the caller's path
        // and emits its own private <log>/compiled/program.json output.
        file = compile(r, &file, ns)?;
        if r.ctx.dry_run {
            doc = Value::Null;
        } else {
            bytes = fs::read(&file).map_err(error)?;
            doc = contract_bytes(&file, &bytes, &[])?;
        }
    } else {
        return Err(usage(format!(
            "{}: expected a tatbot-program or {ARTWORK_SCHEMA} artwork",
            file.display()
        )));
    }
    if !doc.is_null() && doc["arm"] != arm {
        return Err(usage(format!(
            "the program was prepared for the {} arm",
            doc["arm"].as_str().unwrap_or("unknown")
        )));
    }
    let steps = options(r, ns, &doc)?;
    if !doc.is_null() {
        if !steps.is_empty() {
            doc = contract_bytes(&file, &bytes, &steps)?;
            if !r.ctx.dry_run {
                let data = serde_json::to_vec(&doc).map_err(error)?;
                file = stage_program(r, &data)?;
                r.say(&format!("# prepared {}", file.display()));
            }
        } else if !compiled_artwork && !r.ctx.dry_run {
            file = stage_program(r, &bytes)?;
        }
    }
    let substrate = doc["substrate"].as_str().map(String::from);
    if ns["works_on"].is_null()
        && substrate.is_none()
        && !r.ctx.dry_run
        && ns["resume"].as_str().is_none_or(|s| s.is_empty())
    {
        r.say("# the program does not say what it works on: the body tracker is not read, as over a practice part (--works-on person)")
    }
    Ok((file, substrate))
}
