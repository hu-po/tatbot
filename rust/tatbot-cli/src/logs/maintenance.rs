//! Index maintenance and the shell writer's lifecycle. All index replacements
//! share the append lock and the same record format as the fallback writer.
use super::{dir_size, fleet::node_of, human_bytes, index_runs, log_root, read_runs};
use crate::{
    Ctx, gates, json_pretty,
    runlog::{self, RunLog, Start},
};
use chrono::{DateTime, SecondsFormat, Utc};
use clap::Parser;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    io::{self, Write},
    os::unix::fs::{MetadataExt, symlink},
    path::{Path, PathBuf},
    process::Command,
};

const HELP: &str = "tatbot logs — find the full log of a run on its owner

  last [workflow] [--tail N]        read the latest run
  list [workflow] [-n N] [--node NAME | --all-nodes]
  show <run-id> [--tail N]          read the record and console tail
  tail <run-id> [-f] [--file NAME]  follow a local console
  fetch <run-id> [--node NAME] [--all]
  count <workflow> [--expect N --before M]
  root                              print the resolved log root
  du                                report space per workflow
  prune [workflow] [--budget S] [--yes]
  adopt <root>                      move finished runs from a separate root
  reindex --legacy                  index legacy files
  compact                           merge index rows
  selftest                          write and check a sample run

Shell launchers write runs with begin, artifact and end.
Use --json with list or last. Pruning previews the result unless --yes is given.";

#[derive(Parser)]
#[command(name = "tatbot logs")]
enum Action {
    Begin {
        #[arg(long)]
        workflow: String,
        #[arg(long)]
        argv0: Option<String>,
        #[arg(long)]
        parent_pid: Option<u32>,
        #[arg(long)]
        set: Vec<String>,
    },
    End {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long, default_value_t = 0)]
        exit_code: i32,
    },
    Artifact {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        path: PathBuf,
    },
    Reindex {
        #[arg(long)]
        legacy: bool,
    },
    Compact,
    Adopt {
        source: PathBuf,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
    Selftest,
}

fn compact(root: &Path, out: &mut dyn Write) -> io::Result<()> {
    fs::create_dir_all(root)?;
    let path = root.join("index.jsonl");
    let file = OpenOptions::new().create(true).append(true).open(&path)?;
    file.lock()?;
    if file.metadata()?.ino() != path.metadata()?.ino() {
        return Err(io::Error::other(
            "index replaced during compaction; try again",
        ));
    }
    let rows = read_runs(root, None, true)?;
    let tmp = path.with_extension(format!("jsonl.{}.tmp", std::process::id()));
    let mut handle = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
    let result = (|| {
        for row in &rows {
            writeln!(handle, "{}", Value::Object(row.clone()))?
        }
        handle.sync_all()?;
        fs::rename(&tmp, &path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result?;
    writeln!(out, "compacted to {} rows", rows.len())
}
fn children(root: &Path) -> io::Result<Vec<PathBuf>> {
    let mut entries = Vec::new();
    for row in fs::read_dir(root)? {
        let e = row?;
        if !e.file_type()?.is_symlink() {
            entries.push(e.path())
        }
    }
    entries.sort();
    Ok(entries)
}

fn reindex(ctx: &Ctx, legacy: bool, out: &mut dyn Write) -> io::Result<()> {
    let root = log_root(&ctx.repo);
    let known: BTreeSet<String> = index_runs(&ctx.repo, None)
        .iter()
        .filter_map(|r| r["run_id"].as_str().map(String::from))
        .collect();
    let mut added = 0;
    if legacy {
        for dir in children(&root)?.into_iter().filter(|d| d.is_dir()) {
            let wf = dir.file_name().unwrap().to_string_lossy();
            if wf.starts_with('.') {
                continue;
            }
            for entry in children(&dir)? {
                let id = entry.file_name().unwrap().to_string_lossy();
                if known.contains(id.as_ref())
                    || id == "latest"
                    || entry.is_dir() && node_of(&id).is_some()
                {
                    continue;
                }
                let stat = entry.metadata()?;
                let size = if stat.is_dir() {
                    dir_size(&entry)
                } else {
                    stat.len()
                };
                let ended = DateTime::<Utc>::from(stat.modified()?)
                    .to_rfc3339_opts(SecondsFormat::Secs, true);
                runlog::append(
                    &root.join("index.jsonl"),
                    json!({"schema_version":1,"schema":"legacy","run_id":id,"workflow":wf,"node":ctx.node,"status":"legacy","dir":entry,"bytes":size,"ended_at":ended}),
                )?;
                added += 1;
            }
        }
    }
    writeln!(out, "indexed {added} legacy entries")
}

fn selftest(ctx: &Ctx, out: &mut dyn Write, err: &mut dyn Write) -> io::Result<()> {
    let mut run = RunLog::begin(
        ctx,
        Start {
            workflow: "selftest",
            command: ctx.argv.clone(),
            parent: None,
            key: json!({"selftest":true}),
            prune: false,
        },
        &BTreeMap::new(),
        err,
    )?;
    run.event("phase", json!({"name":"check"}));
    run.say("info line");
    fs::write(run.dir.join("debug.log"), "debug line reaches the file\n")?;
    let path = run.dir.join("probe.txt");
    fs::write(&path, "hello")?;
    run.artifact(&path)?;
    run.update(|m| {
        m["summary"] = json!("selftest ok");
        Ok(())
    })?;
    run.finalize(0)?;
    let meta: Value = serde_json::from_slice(&fs::read(run.dir.join("meta.json"))?)?;
    if !run.dir.join("run.jsonl").is_file()
        || !path.is_file()
        || meta["status"] != "ok"
        || !index_runs(&ctx.repo, None)
            .iter()
            .any(|r| r["run_id"] == run.run_id)
    {
        return Err(io::Error::other(format!("FAIL {}", run.dir.display())));
    }
    writeln!(out, "PASS {}", run.dir.display())
}

struct Adoption<'a> {
    source: PathBuf,
    root: PathBuf,
    ctx: &'a Ctx,
    rows: BTreeMap<String, Value>,
}
impl Adoption<'_> {
    fn transfer(&self, dir: &Path, dest: &Path, meta: &Value) -> io::Result<()> {
        let parent = dest.parent().unwrap();
        if parent.is_symlink() {
            return Err(io::Error::other(
                "refusing a symlinked destination workflow",
            ));
        }
        fs::create_dir_all(parent)?;
        let id = dir.file_name().unwrap().to_string_lossy();
        let wf = parent.file_name().unwrap().to_string_lossy();
        // mv can cross filesystems. -T prevents nesting on a collision and -n
        // ensures a simultaneous adopter cannot overwrite another record.
        let p = Command::new("mv")
            .args(["-nT", "--"])
            .arg(dir)
            .arg(dest)
            .status()?;
        if !p.success() || dir.try_exists()? {
            return Err(io::Error::other(format!(
                "cannot move {} to {}",
                dir.display(),
                dest.display()
            )));
        }
        runlog::replace(
            &dest.join("ADOPTED"),
            &json!({"from":dir,"at":runlog::timestamp(),"policy":"adopted"}),
        )?;
        let mut row = json!({"schema_version":1,"run_id":id,"workflow":wf,"node":meta["node"]["hostname"].as_str().unwrap_or(&self.ctx.node),"git":meta["git"]["short"],"dirty":meta["git"]["dirty"]});
        for k in [
            "started_at",
            "key",
            "exit_code",
            "ended_at",
            "duration_s",
            "counters",
            "summary",
        ] {
            row[k] = meta[k].clone()
        }
        if let Some(data) = self.rows.get(id.as_ref()).and_then(Value::as_object) {
            row.as_object_mut().unwrap().extend(data.clone())
        }
        row.as_object_mut().unwrap().remove("pid");
        row["status"] = meta["status"].clone();
        row["dir"] = json!(dest);
        row["adopted_from"] = json!(dir);
        row["t"] = json!(runlog::timestamp());
        runlog::append(&self.root.join("index.jsonl"), row)?;
        runlog::append(
            &self.source.join("index.jsonl"),
            json!({"schema_version":1,"run_id":id,"workflow":wf,"status":meta["status"],"dir":dest,"adopted_to":dest,"t":runlog::timestamp()}),
        )?;
        let latest = parent.join("latest");
        if !latest.try_exists()?
            || fs::read_link(&latest).is_ok_and(|v| v.as_os_str() < dest.file_name().unwrap())
        {
            let tmp = parent.join(format!(".latest.{id}"));
            if symlink(dest.file_name().unwrap(), &tmp).is_ok() {
                let _ = fs::rename(tmp, latest);
            }
        }
        Ok(())
    }

    fn apply(&self, dry: bool) -> io::Result<Value> {
        let before = dir_size(&self.source);
        let mut after = before;
        let (mut left, mut moved) = (Vec::new(), Vec::new());
        for dir in children(&self.source)?.into_iter().filter(|p| p.is_dir()) {
            let wf = dir.file_name().unwrap().to_string_lossy();
            if wf.starts_with('.') {
                continue;
            }
            for path in children(&dir)?.into_iter().filter(|p| p.is_dir()) {
                let id = path.file_name().unwrap().to_string_lossy();
                if node_of(&id).is_none() {
                    continue;
                }
                let dest = self.root.join(wf.as_ref()).join(id.as_ref());
                let file = path.join("meta.json");
                let meta = fs::read(file)
                    .ok()
                    .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                    .unwrap_or_default();
                let why = if !meta.is_object() {
                    Some("meta.json unreadable")
                } else if !meta["status"].is_string() || meta["status"] == "running" {
                    Some("not finished")
                } else if dest.try_exists()? || dest.is_symlink() {
                    Some("already in this log root")
                } else {
                    None
                };
                if let Some(reason) = why {
                    left.push(json!({"run_id":id,"workflow":wf,"reason":reason}));
                    continue;
                }
                let size = dir_size(&path);
                moved.push(json!({"run_id":id,"workflow":wf,"dir":dest,"bytes":size}));
                after = after.saturating_sub(size);
                if !dry {
                    self.transfer(&path, &dest, &meta)?
                }
            }
        }
        if !dry {
            after = dir_size(&self.source)
        }
        Ok(
            json!({"source":self.source,"root":self.root,"dry_run":dry,"bytes_before":before,"bytes_after":after,"adopted":moved,"left":left}),
        )
    }
}

fn adopt(
    ctx: &Ctx,
    path: PathBuf,
    dry: bool,
    as_json: bool,
    out: &mut dyn Write,
) -> io::Result<()> {
    let source = gates::expand_tilde(path).canonicalize()?;
    let mut root = std::path::absolute(log_root(&ctx.repo))?;
    // Resolve existing ancestors even on the first import before a root exists.
    let mut rest = vec![];
    while !root.try_exists()? {
        rest.push(
            root.file_name()
                .ok_or_else(|| io::Error::other("invalid root"))?
                .to_owned(),
        );
        root.pop();
    }
    root = root.canonicalize()?;
    for part in rest.into_iter().rev() {
        root.push(part)
    }
    if root.starts_with(&source) || source.starts_with(&root) || !source.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected another log root outside this one",
        ));
    }
    let rows = read_runs(&source, None, false)?
        .into_iter()
        .map(|row| {
            (
                row["run_id"].as_str().unwrap().to_owned(),
                Value::Object(row),
            )
        })
        .collect();
    let result = Adoption {
        source,
        root,
        ctx,
        rows,
    }
    .apply(dry)?;
    if as_json {
        return writeln!(out, "{}", json_pretty(&result));
    }
    let verb = if dry { "would adopt" } else { "adopted" };
    let moved = result["adopted"].as_array().unwrap();
    let left = result["left"].as_array().unwrap();
    let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
    let size = |v: &Value| human_bytes(v.as_u64().unwrap_or(0));
    for row in moved {
        writeln!(
            out,
            "{verb} {} ({}, {}) -> {}",
            text(&row["run_id"]),
            text(&row["workflow"]),
            size(&row["bytes"]),
            text(&row["dir"])
        )?
    }
    for row in left {
        writeln!(
            out,
            "left {} ({}): {}",
            text(&row["run_id"]),
            text(&row["workflow"]),
            text(&row["reason"])
        )?
    }
    writeln!(
        out,
        "{}: {} before, {} after; {} runs {verb} into {}, {} left",
        text(&result["source"]),
        size(&result["bytes_before"]),
        size(&result["bytes_after"]),
        moved.len(),
        text(&result["root"]),
        left.len()
    )
}

fn action(ctx: &Ctx, act: Action, out: &mut dyn Write, err: &mut dyn Write) -> io::Result<i32> {
    match act {
        Action::Begin {
            workflow,
            argv0,
            parent_pid,
            set,
        } => {
            let mut key = json!({});
            for pair in set {
                let (k, v) = pair.split_once('=').unwrap_or((&pair, ""));
                key[k] = json!(v)
            }
            let command = argv0.map(|a| vec![a]).unwrap_or_else(|| ctx.argv.clone());
            let run = RunLog::begin(
                ctx,
                Start {
                    workflow: &workflow,
                    command,
                    parent: parent_pid,
                    key,
                    prune: true,
                },
                &BTreeMap::new(),
                err,
            )?;
            writeln!(out, "{}", run.dir.display())
        }
        Action::Artifact { dir, path } => RunLog::attach(&dir)?.artifact(&path),
        Action::End { dir, exit_code } => {
            let mut run = RunLog::attach(&dir)?;
            run.finalize(exit_code)?;
            let meta: Value = serde_json::from_slice(&fs::read(dir.join("meta.json"))?)?;
            writeln!(
                err,
                "=== tatbot-run end {} exit={exit_code} {}s  ->  scripts/tatbot-logs show {} ===",
                run.run_id, meta["duration_s"], run.run_id
            )
        }
        Action::Selftest => selftest(ctx, out, err),
        Action::Adopt {
            source,
            dry_run,
            json,
        } => adopt(ctx, source, dry_run, json, out),
        Action::Compact => compact(&log_root(&ctx.repo), out),
        Action::Reindex { legacy } => reindex(ctx, legacy, out),
    }?;
    Ok(0)
}
pub(super) fn execute(ctx: &Ctx, args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    if args.is_empty() || matches!(args[0].as_str(), "--help" | "-h") {
        let _ = writeln!(out, "{HELP}");
        return 0;
    }
    let act = match Action::try_parse_from(
        std::iter::once("tatbot logs").chain(args.iter().map(String::as_str)),
    ) {
        Ok(v) => v,
        Err(e) => {
            if e.exit_code() == 0 {
                let _ = write!(out, "{e}");
            } else {
                let _ = write!(err, "{e}");
            }
            return e.exit_code();
        }
    };
    match action(ctx, act, out, err) {
        Ok(code) => code,
        Err(e) => {
            let _ = writeln!(err, "{}: {e}", args[0]);
            if e.kind() == io::ErrorKind::InvalidInput {
                2
            } else {
                1
            }
        }
    }
}
