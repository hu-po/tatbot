//! Native workflow writer. The Python tools and kiosk share these records.
//! Start and terminal rows are distinct so an interrupted writer stays visible.
use crate::{Ctx, logs, logs::retention};
use chrono::{Local, SecondsFormat, Utc};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    env,
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Command, id},
    time::Instant,
};

pub(crate) fn timestamp() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true)
}

pub(crate) fn replace(path: &Path, doc: &Value) -> io::Result<()> {
    let tmp = path.with_extension(format!("json.{}.tmp", id()));
    let mut file = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
    let result = (|| {
        writeln!(file, "{doc}")?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

pub(crate) fn append(path: &Path, mut row: Value) -> io::Result<()> {
    if row.to_string().len() > 4000 {
        for value in row.as_object_mut().unwrap().values_mut() {
            if let Some(s) = value.as_str()
                && s.len() > 500
            {
                *value = json!(s.chars().take(500).collect::<String>())
            }
        }
        row["_truncated"] = json!(true);
    }
    let data = format!("{row}\n");
    for _ in 0..3 {
        let mut file = OpenOptions::new().append(true).create(true).open(path)?;
        file.lock()?;
        #[cfg(unix)]
        {
            // Index compaction can replace the file between open and flock.
            use std::os::unix::fs::MetadataExt;
            if file.metadata()?.ino() != path.metadata()?.ino() {
                continue;
            }
        }
        return file.write_all(data.as_bytes());
    }
    Err(io::Error::other("run index changed during update"))
}

fn git_meta(repo: &Path) -> Value {
    let git = |args: &[&str]| -> Option<String> {
        let p = Command::new("timeout")
            .args(["5", "git", "--no-optional-locks"])
            .args(args)
            .current_dir(repo)
            .output()
            .ok()?;
        p.status
            .success()
            .then(|| String::from_utf8_lossy(&p.stdout).trim_end().to_string())
    };
    let mut row = json!({"repo":repo});
    if let Some(sha) = git(&["rev-parse", "HEAD"]) {
        row["short"] = json!(sha.chars().take(7).collect::<String>());
        row["sha"] = json!(sha);
    }
    for (name, args) in [
        ("branch", &["rev-parse", "--abbrev-ref", "HEAD"][..]),
        ("committed_at", &["log", "-1", "--format=%cI"]),
        (
            "upstream",
            &["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
        ),
    ] {
        if let Some(v) = git(args) {
            row[name] = json!(v)
        }
    }
    if let Some(upstream) = row["upstream"].as_str()
        && let Some(counts) = git(&[
            "rev-list",
            "--left-right",
            "--count",
            &format!("{upstream}...HEAD"),
        ])
    {
        for (k, n) in ["behind", "ahead"].iter().zip(counts.split_whitespace()) {
            row[*k] = json!(n.parse::<u64>().ok());
        }
    }
    if let Some(status) = git(&["status", "--porcelain"]) {
        row["dirty"] = json!(!status.is_empty());
        row["dirty_files"] = json!(
            status
                .lines()
                .take(40)
                .filter_map(|s| s.get(3..))
                .collect::<Vec<_>>()
        );
    }
    row
}

fn environment(extra: &BTreeMap<String, String>) -> Value {
    let mut out = json!({});
    for name in [
        "DISPLAY",
        "CUDA_VISIBLE_DEVICES",
        "VIRTUAL_ENV",
        "HF_HOME",
        "CONDA_DEFAULT_ENV",
        "ROS_DOMAIN_ID",
        "LD_LIBRARY_PATH",
    ] {
        out[name] = json!(extra.get(name).cloned().or_else(|| env::var(name).ok()));
    }
    for (k, v) in env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .chain(extra.clone())
    {
        if k.starts_with("TATBOT_")
            && !["_PASSWORD", "_TOKEN", "_SECRET", "_KEY", "_CREDENTIALS"]
                .iter()
                .any(|s| k.to_ascii_uppercase().contains(s))
        {
            out[k] = json!(v)
        }
    }
    out
}

pub(crate) struct RunLog {
    pub dir: PathBuf,
    pub run_id: String,
    workflow: String,
    started: Instant,
    seq: u64,
    index: PathBuf,
}

pub(crate) struct Start<'a> {
    pub workflow: &'a str,
    pub command: Vec<String>,
    pub parent: Option<u32>,
    pub key: Value,
    pub prune: bool,
}

impl RunLog {
    pub fn start(
        ctx: &Ctx,
        workflow: &str,
        argv: &[String],
        envs: &BTreeMap<String, String>,
        err: &mut dyn Write,
    ) -> io::Result<Self> {
        let mut command = vec!["tatbot-cli".to_owned()];
        command.extend_from_slice(argv);
        Self::begin(
            ctx,
            Start {
                workflow,
                command,
                parent: None,
                key: json!({}),
                prune: true,
            },
            envs,
            err,
        )
    }

    pub fn begin(
        ctx: &Ctx,
        opts: Start,
        envs: &BTreeMap<String, String>,
        err: &mut dyn Write,
    ) -> io::Result<Self> {
        let Start {
            workflow,
            command,
            parent,
            key,
            prune,
        } = opts;
        if workflow.is_empty() || workflow.starts_with('.') || workflow.contains(['/', '\\']) {
            return Err(io::Error::other("invalid workflow name"));
        }
        let pid = parent.unwrap_or_else(id);
        let root = logs::log_root(&ctx.repo);
        let config = retention::config(&ctx.repo);
        let retention_policy = match &config {
            Ok(cfg) => retention::policy(cfg, workflow),
            Err(e) => {
                let _ = writeln!(
                    err,
                    "runlog: retaining all runs because the policy could not be loaded: {e}"
                );
                json!({"enabled":false})
            }
        };
        let parent = root.join(workflow);
        let node = &ctx.node;
        if node.is_empty() || node.contains('/') || node.contains('\\') {
            return Err(io::Error::other("invalid run node"));
        }
        fs::create_dir_all(&parent)?;
        let mut random = File::open("/dev/urandom")?;
        let (dir, run_id) = loop {
            let mut suffix = [0u8; 2];
            random.read_exact(&mut suffix)?;
            let run_id = format!(
                "{}-{node}-{}",
                Utc::now().format("%Y%m%dT%H%M%SZ"),
                hex::encode(suffix)
            );
            let dir = parent.join(&run_id);
            match fs::create_dir(&dir) {
                Ok(()) => break (dir, run_id),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        let mut log = Self {
            dir,
            run_id,
            workflow: workflow.into(),
            started: Instant::now(),
            seq: 0,
            index: root.join("index.jsonl"),
        };
        let mut meta = json!({
            "schema_version":1,"run_id":log.run_id,"workflow":workflow,"status":"running","exit_code":null,
            "node":{"hostname":node,"user":env::var("USER").unwrap_or_default(),"pid":pid,"kernel":fs::read_to_string("/proc/sys/kernel/osrelease").ok().map(|s|s.trim().to_string())},
            "cmd":{"argv":command,"cwd":env::current_dir().ok()},"env":environment(envs),"versions":{"tatbot_cli":env!("CARGO_PKG_VERSION")},
            "artifacts":[],"counters":{"warn":0,"error":0,"estop":0,"overforce":0},"summary":null,"keep":false,
            "started_at":timestamp(),"started_local":Local::now().format("%Y-%m-%d %H:%M:%S %Z").to_string(),"ended_at":null,"duration_s":null,
            "git":git_meta(&ctx.repo),"retention":retention_policy,"key":key
        });
        if workflow == "ros-cli" && command.first().is_some_and(|arg| arg == "tatbot-cli") {
            let argv = &command[1..];
            meta["verb"] = json!(argv.first());
            meta["backend_argv"] = json!(argv);
        }
        replace(&log.dir.join("meta.json"), &meta)?;
        File::create(log.dir.join("console.log"))?;
        log.event("run.start", json!({"workflow":workflow,"argv":command}));
        log.index_row(&meta, false)?;
        #[cfg(unix)]
        {
            let tmp = parent.join(format!(".latest.{}", log.run_id));
            if std::os::unix::fs::symlink(&log.run_id, &tmp).is_ok() {
                let _ = fs::rename(tmp, parent.join("latest"));
            }
        }
        let _ = writeln!(
            err,
            "=== tatbot-run start {} pid={} log={} ===",
            log.run_id,
            pid,
            log.dir.display()
        );
        if prune && let Ok(cfg) = config {
            retention::startup(ctx, &root, workflow, &cfg, err);
        }
        Ok(log)
    }

    pub fn attach(dir: &Path) -> io::Result<Self> {
        let metadata: Value = serde_json::from_slice(&fs::read(dir.join("meta.json"))?)?;
        Self::from_metadata(dir, &metadata)
    }

    fn from_metadata(dir: &Path, metadata: &Value) -> io::Result<Self> {
        let workflow = dir
            .parent()
            .ok_or_else(|| io::Error::other("missing workflow"))?;
        let name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| io::Error::other("missing run id"))?;
        let label = workflow
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| io::Error::other("missing workflow name"))?;
        if metadata["run_id"] != name || metadata["workflow"] != label {
            return Err(io::Error::other("run directory and record disagree"));
        }
        let start = metadata["started_at"]
            .as_str()
            .and_then(logs::timestamp)
            .and_then(|then| (Utc::now() - then).to_std().ok())
            .and_then(|age| Instant::now().checked_sub(age))
            .unwrap_or_else(Instant::now);
        Ok(Self {
            dir: dir.to_path_buf(),
            run_id: name.into(),
            workflow: label.into(),
            started: start,
            seq: 0,
            index: workflow
                .parent()
                .ok_or_else(|| io::Error::other("missing log root"))?
                .join("index.jsonl"),
        })
    }

    pub fn artifact(&mut self, path: &Path) -> io::Result<()> {
        let mut entry = json!({"name":path.file_name().and_then(|s|s.to_str()),"path":path});
        if let Ok(m) = path.metadata()
            && m.is_file()
        {
            entry["bytes"] = json!(m.len())
        }
        self.update(|meta| {
            let entries = meta
                .as_object_mut()
                .ok_or_else(|| io::Error::other("invalid metadata"))?
                .entry("artifacts")
                .or_insert_with(|| json!([]));
            entries
                .as_array_mut()
                .ok_or_else(|| io::Error::other("invalid artifacts"))?
                .push(entry.clone());
            Ok(())
        })?;
        self.event("artifact", entry);
        Ok(())
    }

    pub fn update(&self, apply: impl FnOnce(&mut Value) -> io::Result<()>) -> io::Result<()> {
        let lock = File::open(&self.dir)?;
        lock.lock()?;
        let path = self.dir.join("meta.json");
        let mut meta: Value = serde_json::from_slice(&fs::read(&path)?)?;
        apply(&mut meta)?;
        replace(&path, &meta)
    }

    pub fn say(&self, line: &str) {
        if let Ok(mut file) = OpenOptions::new()
            .append(true)
            .open(self.dir.join("console.log"))
        {
            let _ = file.write_all(format!("{line}\n").as_bytes());
        }
    }

    pub fn event(&mut self, kind: &str, mut fields: Value) {
        self.seq += 1;
        fields["seq"] = json!(self.seq);
        fields["kind"] = json!(kind);
        fields["t"] = json!(timestamp());
        fields["mono"] = json!(self.started.elapsed().as_millis() as f64 / 1000.);
        fields["pid"] = json!(id());
        let _ = append(&self.dir.join("run.jsonl"), fields);
    }

    fn index_row(&self, meta: &Value, terminal: bool) -> io::Result<()> {
        let mut row = json!({"schema_version":1,"run_id":self.run_id,"workflow":self.workflow,"node":meta["node"]["hostname"],"dir":self.dir,"status":meta["status"],"t":timestamp()});
        if terminal {
            for k in ["exit_code", "ended_at", "duration_s", "counters", "summary"] {
                row[k] = meta[k].clone()
            }
            row["artifacts"] = json!(
                meta["artifacts"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|v| &v["name"])
                    .collect::<Vec<_>>()
            );
        } else {
            row["started_at"] = meta["started_at"].clone();
            row["pid"] = meta["node"]["pid"].clone();
            row["git"] = meta["git"]["short"].clone();
            row["dirty"] = meta["git"]["dirty"].clone();
            row["key"] = meta.get("key").cloned().unwrap_or_else(|| json!({}));
        }
        append(&self.index, row)
    }

    pub fn finish(&mut self, code: i32, err: &mut dyn Write) {
        if let Err(e) = self.finalize(code) {
            let _ = writeln!(err, "tatbot: cannot finalize run log: {e}");
        }
        let _ = writeln!(
            err,
            "=== tatbot-run end {} exit={code} log={} ===",
            self.run_id,
            self.dir.display()
        );
    }

    pub(crate) fn finalize(&mut self, code: i32) -> io::Result<()> {
        let lock = File::open(&self.dir)?;
        lock.lock()?;
        let path = self.dir.join("meta.json");
        let mut meta: Value = serde_json::from_slice(&fs::read(&path)?)?;
        if meta["status"] != "running" {
            return Ok(());
        }
        let status = match code {
            0 => "ok",
            130 => "interrupted",
            124 => "timeout",
            _ => "fail",
        };
        let duration = self.started.elapsed().as_millis() as f64 / 1000.;
        meta["status"] = json!(status);
        meta["exit_code"] = json!(code);
        meta["ended_at"] = json!(timestamp());
        meta["duration_s"] = json!(duration);
        if let Some(obj) = meta.as_object_mut() {
            obj.remove("ci_wait");
        }
        if let Ok(file) = File::open(self.dir.join("console.log")) {
            meta["counters"]["console_bytes"] = json!(file.metadata()?.len());
            if meta["counters"]["estop"] == 0 {
                let count = BufReader::new(file)
                    .split(b'\n')
                    .map_while(Result::ok)
                    .filter(|line| line.starts_with(b"E-STOP:"))
                    .count();
                meta["counters"]["estop"] = json!(count);
            }
        }
        replace(&path, &meta)?;
        drop(lock);
        self.event(
            "run.end",
            json!({"status":status,"exit_code":code,"duration_s":duration}),
        );
        self.index_row(&meta, true)
    }
}
