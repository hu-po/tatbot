//! Retention is shared by explicitly requested maintenance and the synchronous
//! preflight of a native writer. No writer opens a network connection for
//! citations or leaves a deletion task running after startup.
use super::{dir_size, fleet::node_of, human_bytes, log_root, timestamp};
use crate::{Ctx, gates, runlog};
use chrono::Utc;
use clap::Parser;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    ffi::CString,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    os::unix::{ffi::OsStrExt, fs::OpenOptionsExt},
    path::{Component, Path, PathBuf},
    process::Command,
    time::Instant,
};

type Names = BTreeSet<String>;
fn merge(dst: &mut Value, src: Value) {
    if let Value::Object(src) = src
        && let Some(dest) = dst.as_object_mut()
    {
        for (key, value) in src {
            if value.is_object()
                && let Some(old) = dest.get_mut(&key).filter(|v| v.is_object())
            {
                merge(old, value)
            } else {
                dest.insert(key, value);
            }
        }
    }
}
pub(crate) fn config(repo: &Path) -> io::Result<Value> {
    let mut cfg = json!({"prune_budget_s":20,"stale_running_hours":24,
 "default":{"class":"text","keep_days":90,"keep_runs":500},
 "workflows":{"vision":{"class":"media","keep_days":7,"keep_runs":5},
 "calib":{"class":"media","keep_days":30,"keep_runs":20},"selftest":{"class":"text","keep_days":1,"keep_runs":5},
 "legacy":{"enabled":false}}});
    for path in [
        repo.join("config/runlog.json"),
        gates::expand_tilde("~/.config/tatbot/runlog.json"),
    ] {
        if path.try_exists()? {
            let data: Value =
                serde_json::from_slice(&fs::read(&path)?).map_err(io::Error::other)?;
            if !data.is_object() {
                return Err(io::Error::other(format!(
                    "{} must be a JSON object",
                    path.display()
                )));
            }
            merge(&mut cfg, data);
        }
    }
    Ok(cfg)
}
pub(crate) fn policy(cfg: &Value, workflow: &str) -> Value {
    let mut result = cfg["default"].clone();
    merge(&mut result, cfg["workflows"][workflow].clone());
    result
}

fn safe_path(path: &Path) -> bool {
    !path.as_os_str().is_empty() && path.components().all(|c| matches!(c, Component::Normal(_)))
}
fn valid_workflow(name: &str) -> bool {
    !name.starts_with('.') && !name.contains('/') && safe_path(Path::new(name))
}
fn age(meta: &Value) -> Option<f64> {
    let then = ["ended_at", "started_at"]
        .iter()
        .find_map(|k| meta[*k].as_str().filter(|s| !s.is_empty()))
        .and_then(timestamp)?;
    Some((Utc::now() - then).num_seconds() as f64 / 86400.)
}

fn locked(path: &Path, dir: bool, dry: bool) -> Option<File> {
    let flags = libc::O_NOFOLLOW | libc::O_NONBLOCK | if dir { libc::O_DIRECTORY } else { 0 };
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(flags)
        .open(path)
        .ok()?;
    if dry {
        file.try_lock_shared().ok()?
    } else {
        file.try_lock().ok()?
    }
    Some(file)
}

struct Candidate {
    path: PathBuf,
    id: String,
    adopted: bool,
}
impl Candidate {
    fn read(&self, ctx: &Ctx, cfg: &Value) -> Option<(Value, f64)> {
        if self.path.is_symlink()
            || env::var("TATBOT_RUN_ID").as_ref() == Ok(&self.id)
            || self.path.join("KEEP").try_exists().unwrap_or(true)
        {
            return None;
        }
        let meta_path = self.path.join("meta.json");
        if meta_path.is_symlink() || !meta_path.is_file() {
            return None;
        }
        let meta: Value = serde_json::from_slice(&fs::read(meta_path).ok()?).ok()?;
        let age = age(&meta)?;
        if !meta.is_object()
            || !meta["status"].is_string()
            || !matches!(meta["keep"], Value::Null | Value::Bool(false))
        {
            return None;
        }
        if meta["status"] == "running" {
            if age * 24. < cfg["stale_running_hours"].as_f64()? {
                return None;
            }
            if meta["node"]["hostname"] == ctx.node {
                let pid = meta["node"]["pid"].as_u64()?;
                if Path::new(&format!("/proc/{pid}"))
                    .try_exists()
                    .unwrap_or(true)
                {
                    return None;
                }
            }
        }
        Some((meta, age))
    }
    fn whole(&self, work: &Prune, meta: &Value) -> io::Result<u64> {
        let bytes = dir_size(&self.path);
        let id = &self.id;
        let wf = work.workflow;
        if !work.dry {
            let dir = self.path.parent().unwrap().join(".pruned");
            fs::create_dir_all(&dir)?;
            if dir.is_symlink() {
                return Err(io::Error::other("refusing a symlinked archive"));
            }
            runlog::replace(&dir.join(format!("{id}.meta.json")), meta)?;
            runlog::append(
                &work.root.join("index.jsonl"),
                json!({"schema_version":1,"run_id":id,"workflow":wf,"node":work.ctx.node,"status":"pruned","pruned_at":runlog::timestamp(),"data_present":false,"bytes_freed":bytes}),
            )?;
            fs::remove_dir_all(&self.path)?;
        }
        Ok(bytes)
    }
}

fn matches(parent: &Path, pattern: &str) -> Vec<PathBuf> {
    let path = Path::new(pattern);
    if !safe_path(path) {
        return vec![];
    }
    let mut entries = vec![parent.to_path_buf()];
    for piece in path.iter() {
        let Ok(pattern) = CString::new(piece.as_bytes()) else {
            return vec![];
        };
        let mut next = Vec::new();
        for root in entries {
            if root.is_symlink() {
                continue;
            }
            for entry in fs::read_dir(root).into_iter().flatten().flatten() {
                let Ok(name) = CString::new(entry.file_name().as_bytes()) else {
                    continue;
                };
                // SAFETY: both patterns and filenames are NUL-terminated, live for this call.
                if unsafe { libc::fnmatch(pattern.as_ptr(), name.as_ptr(), 0) } == 0 {
                    next.push(entry.path())
                }
            }
        }
        entries = next;
    }
    if pattern.ends_with('/') {
        entries.retain(|p| p.is_dir())
    }
    entries
}

fn paths(root: &Path, patterns: &Value, taken: &BTreeSet<PathBuf>) -> Vec<PathBuf> {
    let matches: BTreeSet<PathBuf> = patterns
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .flat_map(|pat| matches(root, pat))
        .collect();
    let covered = matches.union(taken).cloned().collect::<BTreeSet<_>>();
    matches
        .iter()
        .filter(|path| {
            !taken.contains(*path) && !path.ancestors().skip(1).any(|p| covered.contains(p))
        })
        .cloned()
        .collect()
}

fn days(policy: &Value, meta: &Value, stage: &str) -> Option<f64> {
    let d = policy[format!("{stage}_days")]
        .as_f64()
        .filter(|v| *v > 0.)?;
    if policy["media_only"] != true {
        return Some(d);
    }
    if !matches!(
        meta["status"].as_str(),
        Some("ok" | "fail" | "timeout" | "interrupted")
    ) || meta["ended_at"].as_str()?.is_empty()
    {
        return None;
    }
    if meta["status"] != "ok" || meta["summary"]["complete"] == false {
        return policy["failed_media_days"]
            .as_f64()
            .filter(|v| *v > 0.)
            .map(|v| v.max(d));
    }
    Some(d)
}

fn strip(
    run: &Candidate,
    policy: &Value,
    meta: &mut Value,
    stage: &str,
    dry: bool,
    taken: &mut BTreeSet<PathBuf>,
) -> io::Result<Option<u64>> {
    let files = paths(&run.path, &policy[stage], taken);
    if files.is_empty() {
        return Ok(None);
    }
    let mut size = 0_u64;
    for path in files {
        let data = fs::symlink_metadata(&path)?;
        if data.is_dir() {
            size = size.saturating_add(dir_size(&path));
            if !dry {
                fs::remove_dir_all(&path)?
            }
        } else {
            size = size.saturating_add(data.len());
            if !dry {
                fs::remove_file(&path)?
            }
        }
        taken.insert(path);
    }
    if !dry {
        meta[format!("{stage}_pruned_at")] = json!(runlog::timestamp());
        meta[format!("{stage}_bytes_freed")] = json!(size);
        runlog::replace(&run.path.join("meta.json"), meta)?;
    }
    Ok(Some(size))
}

struct Prune<'a> {
    ctx: &'a Ctx,
    root: &'a Path,
    workflow: &'a str,
    cfg: &'a Value,
    dry: bool,
    budget: f64,
    references: Option<&'a Names>,
}

impl Prune<'_> {
    fn candidates(&self) -> io::Result<Vec<Candidate>> {
        if !valid_workflow(self.workflow) {
            return Ok(Vec::new());
        }
        let parent = self.root.join(self.workflow);
        match fs::symlink_metadata(&parent) {
            Ok(meta) if meta.file_type().is_symlink() || !meta.file_type().is_dir() => {
                return Ok(Vec::new());
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
        }
        let mut runs = Vec::new();
        for row in fs::read_dir(parent)? {
            let entry = row?;
            let id = entry.file_name().to_string_lossy().into_owned();
            if node_of(&id).is_none() || !entry.file_type()?.is_dir() {
                continue;
            }
            let path = entry.path();
            let adopted = path.join("ADOPTED").is_file();
            runs.push(Candidate { path, id, adopted });
        }
        runs.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(runs)
    }

    fn run(&self, err: &mut dyn Write) -> io::Result<u64> {
        let start = Instant::now();
        let wf = self.workflow;
        let runs = self.candidates()?;
        let policies = [policy(self.cfg, wf), policy(self.cfg, "adopted")];
        let mut counts = [0usize; 2];
        for run in &runs {
            counts[usize::from(run.adopted)] += 1
        }
        let mut freed = 0u64;
        let mut own = vec![];
        for run in &runs {
            if start.elapsed().as_secs_f64() > self.budget {
                let _ = writeln!(
                    err,
                    "prune: budget reached, {} candidates left for the next run",
                    runs.len()
                );
                return Ok(freed);
            }
            let group = usize::from(run.adopted);
            counts[group] -= 1;
            let policy = &policies[group];
            if policy["enabled"] == false
                || (policy["reference_reader"].is_string() && self.references.is_none())
            {
                continue;
            }
            let cited = self.references.is_some_and(|ids| {
                ids.contains(&run.id) || ids.contains(&run.id[run.id.len() - 4..])
            });
            let protected = policy["media_only"] == true
                || cited
                || counts[group] < (policy["keep_runs"].as_u64().unwrap_or(u64::MAX) as usize);
            if !protected
                && let Some(_lock) = locked(&run.path, true, self.dry)
                && let Some((meta, age)) = run.read(self.ctx, self.cfg)
                && policy["keep_days"]
                    .as_f64()
                    .is_some_and(|days| days >= 0. && age >= days)
            {
                match self.whole_run(run, &meta, err) {
                    Ok(size) => {
                        freed = freed.saturating_add(size);
                        continue;
                    }
                    Err(error) => {
                        let _ = writeln!(
                            err,
                            "prune: failed to remove {}: {error}",
                            run.path.display()
                        );
                        continue;
                    }
                }
            }
            if !run.adopted {
                own.push((run, cited))
            }
        }
        Ok(freed.saturating_add(self.strip_aged(&own, &policies[0], start, err)))
    }

    fn strip_aged(
        &self,
        own: &[(&Candidate, bool)],
        policy: &Value,
        start: Instant,
        err: &mut dyn Write,
    ) -> u64 {
        let wf = self.workflow;
        let mut freed = 0u64;
        for (i, (run, cited)) in own.iter().enumerate() {
            if start.elapsed().as_secs_f64() > self.budget {
                break;
            }
            if *cited {
                continue;
            }
            let mut taken = BTreeSet::new();
            for stage in ["record", "media"] {
                if policy[format!("{stage}_days")]
                    .as_f64()
                    .is_none_or(|days| days <= 0.)
                {
                    continue;
                }
                let keep = match policy.get(format!("{stage}_keep_runs")) {
                    None => 0,
                    Some(n) => n.as_u64().unwrap_or(u64::MAX) as usize,
                };
                if own.len() - i <= keep {
                    continue;
                }
                let _campaign = if let Some(file) = policy["media_lock"].as_str() {
                    if !valid_workflow(file) {
                        continue;
                    }
                    let Some(lock) = locked(&run.path.join(file), false, self.dry) else {
                        continue;
                    };
                    Some(lock)
                } else {
                    None
                };
                let Some(_dir) = locked(&run.path, true, self.dry) else {
                    continue;
                };
                let Some((mut meta, age)) = run.read(self.ctx, self.cfg) else {
                    continue;
                };
                if days(policy, &meta, stage).is_none_or(|limit| age < limit) {
                    continue;
                }
                match strip(run, policy, &mut meta, stage, self.dry, &mut taken) {
                    Ok(Some(bytes)) => {
                        freed = freed.saturating_add(bytes);
                        let _ = writeln!(
                            err,
                            "prune: {} {} ({wf}, {} of {stage})",
                            if self.dry { "WOULD strip" } else { "stripped" },
                            run.id,
                            human_bytes(bytes)
                        );
                    }
                    Ok(None) => {}
                    Err(error) => {
                        let _ = writeln!(
                            err,
                            "prune: failed to strip {}: {error}",
                            run.path.display()
                        );
                    }
                }
            }
        }
        freed
    }

    fn whole_run(&self, run: &Candidate, meta: &Value, err: &mut dyn Write) -> io::Result<u64> {
        let bytes = run.whole(self, meta)?;
        let _ = writeln!(
            err,
            "prune: {} {} ({}, {})",
            if self.dry { "WOULD remove" } else { "removed" },
            run.id,
            self.workflow,
            human_bytes(bytes)
        );
        Ok(bytes)
    }
}

pub(crate) fn startup(ctx: &Ctx, root: &Path, workflow: &str, cfg: &Value, err: &mut dyn Write) {
    let prune = Prune {
        ctx,
        root,
        workflow,
        cfg,
        dry: false,
        budget: cfg["prune_budget_s"].as_f64().unwrap_or(0.),
        references: None,
    };
    if let Err(e) = prune.run(err) {
        let _ = writeln!(err, "prune: {e}");
    }
}

fn readers(
    ctx: &Ctx,
    root: &Path,
    workflows: &[String],
    cfg: &Value,
) -> io::Result<BTreeMap<String, Names>> {
    let mut readers = BTreeMap::new();
    for name in workflows {
        let p = policy(cfg, name);
        let Some(script) = p["reference_reader"].as_str().filter(|s| !s.is_empty()) else {
            continue;
        };
        if p["enabled"] == false || !root.join(name).is_dir() || readers.contains_key(script) {
            continue;
        }
        let child = Command::new("timeout")
            .args(["20", "python3"])
            .arg(ctx.repo.join(script))
            .current_dir(&ctx.repo)
            .output()?;
        if !child.status.success() {
            return Err(io::Error::other(format!(
                "{script} exited {}",
                child.status
            )));
        }
        let ids: Vec<String> = serde_json::from_slice(&child.stdout).map_err(io::Error::other)?;
        if !ids.iter().all(|id| {
            node_of(id).is_some()
                || id.len() == 4
                    && id
                        .bytes()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        }) {
            return Err(io::Error::other(format!(
                "{script}: expected an array of run IDs or four-hex suffixes"
            )));
        }
        readers.insert(script.into(), ids.into_iter().collect());
    }
    Ok(readers)
}

#[derive(Parser)]
#[command(name = "tatbot logs prune")]
struct Args {
    workflow: Option<String>,
    #[arg(long)]
    yes: bool,
    #[arg(long)]
    budget: Option<f64>,
}

fn execute(ctx: &Ctx, args: Args, out: &mut dyn Write, err: &mut dyn Write) -> io::Result<()> {
    let cfg = config(&ctx.repo)?;
    let root = log_root(&ctx.repo);
    let mut workflows = if let Some(name) = args.workflow {
        if !valid_workflow(&name) {
            return Err(io::Error::other("expected a workflow name"));
        }
        vec![name]
    } else {
        match fs::read_dir(&root) {
            Ok(entries) => {
                let mut found = Vec::new();
                for row in entries {
                    let row = row?;
                    if let Ok(name) = row.file_name().into_string()
                        && valid_workflow(&name)
                        && root.join(&name).is_dir()
                    {
                        found.push(name);
                    }
                }
                found
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e),
        }
    };
    workflows.sort();
    if !args.yes {
        writeln!(
            out,
            "dry run — nothing will be deleted. Add --yes to execute.\n"
        )?
    }
    let readers = readers(ctx, &root, &workflows, &cfg)
        .map_err(|e| io::Error::other(format!("could not read retention references: {e}")))?;
    let budget = args
        .budget
        .or_else(|| cfg["prune_budget_s"].as_f64())
        .filter(|v| v.is_finite())
        .ok_or_else(|| io::Error::other("invalid budget"))?;
    let mut freed = 0u64;
    for workflow in workflows {
        let policy = policy(&cfg, &workflow);
        let references = policy["reference_reader"]
            .as_str()
            .and_then(|p| readers.get(p));
        let task = Prune {
            ctx,
            root: &root,
            cfg: &cfg,
            workflow: &workflow,
            dry: !args.yes,
            budget,
            references,
        };
        freed = freed.saturating_add(task.run(err)?);
    }
    writeln!(
        out,
        "\n{} {}",
        if args.yes { "freed" } else { "would free" },
        human_bytes(freed)
    )
}

pub(super) fn prune(ctx: &Ctx, args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let opts = match Args::try_parse_from(args) {
        Ok(v) => v,
        Err(e) => {
            let _ = write!(err, "{e}");
            return e.exit_code();
        }
    };
    if let Err(e) = execute(ctx, opts, out, err) {
        let _ = writeln!(err, "prune: {e}");
        return 1;
    }
    0
}
