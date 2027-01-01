//! Resolve one ROS owner and build its command line. A simulator lane is
//! deliberately independent of the ordinary CLI's role forwarding.
use super::{Failure, Result};
use crate::{
    Ctx, EXIT_HW_UNREACHABLE, EXIT_TOOL_FAILED, EXIT_USAGE, EXIT_WRONG_NODE, Launch,
    nodes::{self, shell_quote},
    shell_join,
};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    env,
    io::{self, BufRead, Read, Write},
    process::{Command, Output, Stdio},
    sync::{
        LazyLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

#[derive(Deserialize)]
pub(super) struct SimLanes {
    pub lanes: u8,
    pub domain: u8,
    pub router_port: u16,
    pub endpoint_port: u16,
}

pub(super) static SIM_LANES: LazyLock<SimLanes> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../config/ros-lanes.json")).unwrap()
});

pub(super) struct Target {
    pub node: String,
    pub ssh: Option<String>,
    pub root_arg: String,
    pub root: String,
    pub lane: Option<u8>,
    pub units: Vec<String>,
    pub production: bool,
}

pub(super) fn owner(map: &nodes::NodeMap, role: &str) -> Result<String> {
    let matches = nodes::nodes_with(map, role);
    if matches.len() != 1 {
        return Err((
            EXIT_WRONG_NODE,
            format!(
                "config/nodes.json: expected exactly one {role} node; found {}",
                matches.len()
            ),
        ));
    }
    Ok(matches[0].clone())
}

impl Target {
    pub fn resolve(ctx: &Ctx) -> Result<Self> {
        let map = nodes::load_nodes(&ctx.repo);
        let named = env::var("TATBOT_ROS_NODE").ok().filter(|s| !s.is_empty());
        let text = env::var("TATBOT_ROS_LANE").unwrap_or_default();
        let (node, lane, default_root) = if text.is_empty() {
            (
                match named {
                    Some(n) => n,
                    None => owner(&map, "ros")?,
                },
                None,
                "~/tatbot-ros".into(),
            )
        } else {
            let id = text
                .parse::<u8>()
                .ok()
                .filter(|id| *id < SIM_LANES.lanes && text.bytes().all(|v| v.is_ascii_digit()))
                .ok_or_else(|| {
                    (
                        EXIT_USAGE,
                        format!(
                            "TATBOT_ROS_LANE='{text}': a sim lane is 0-{}",
                            SIM_LANES.lanes - 1
                        ),
                    )
                })?;
            let node = owner(&map, "ros-sim")?;
            if node == owner(&map, "ros")? {
                return Err((
                    EXIT_WRONG_NODE,
                    format!(
                        "{node} holds both ros-sim and ros: a sim lane never runs on the ros node"
                    ),
                ));
            }
            if let Some(other) = named
                && other != node
            {
                return Err((
                    EXIT_WRONG_NODE,
                    format!("a sim lane runs on the ros-sim owner ({node}), not {other}"),
                ));
            }
            (node, Some(id), format!("~/tatbot-ros-sim/{id}"))
        };
        let ssh = if ctx.node == node {
            None
        } else {
            Some(
                nodes::ssh_target(&map, &node)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        (
                            EXIT_WRONG_NODE,
                            format!("{node} has no ssh target in config/nodes.json"),
                        )
                    })?
                    .to_owned(),
            )
        };
        Self::configured(node, ssh, lane, default_root)
    }

    pub(super) fn local(node: &str) -> Result<Self> {
        Self::configured(node.into(), None, None, "~/tatbot-ros".into())
    }

    fn configured(
        node: String,
        ssh: Option<String>,
        lane: Option<u8>,
        default_root: String,
    ) -> Result<Self> {
        let raw = env::var("TATBOT_ROS_ROOT").unwrap_or(default_root);
        let root_arg = if env::var("HOME").ok().as_deref() == Some(&raw) {
            raw
        } else {
            nodes::home_relative(&raw)
        };
        let root = if let Some(path) = root_arg.strip_prefix("~/") {
            format!("$HOME/{}", shell_quote(path))
        } else if root_arg.starts_with('/') {
            shell_quote(&root_arg)
        } else {
            return Err((
                EXIT_USAGE,
                format!("workspace root must be ~/... or absolute, not '{root_arg}'"),
            ));
        };
        let base = root_arg.trim_end_matches('/');
        let production = lane.is_none() && base == "~/tatbot-ros";
        let slug: String = base
            .rsplit('/')
            .next()
            .unwrap_or_default()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        let units = if production {
            vec![
                "tatbot-ros-router.service".into(),
                "tatbot-ros.service".into(),
            ]
        } else if lane.is_some() {
            vec![format!("tatbot-ros-sim-{slug}")]
        } else {
            vec![
                format!("tatbot-ros-lane-{slug}-router.service"),
                format!("tatbot-ros-lane-{slug}.service"),
            ]
        };
        Ok(Self {
            node,
            ssh,
            root_arg,
            root,
            lane,
            units,
            production,
        })
    }

    pub fn dest(&self, sub: &str) -> String {
        if let Some(ssh) = &self.ssh {
            let root = self.root_arg.strip_prefix("~/").unwrap_or(&self.root_arg);
            format!("{ssh}:{root}/{sub}")
        } else {
            format!(
                "{}/{sub}",
                crate::gates::expand_tilde(&self.root_arg).display()
            )
        }
    }

    pub fn domain(&self) -> String {
        self.lane
            .map(|id| (SIM_LANES.domain + id).to_string())
            .unwrap_or_else(|| env::var("TATBOT_ROS_DOMAIN").unwrap_or_else(|_| "0".into()))
    }

    pub fn port(&self) -> String {
        self.lane
            .map(|id| (SIM_LANES.router_port + u16::from(id)).to_string())
            .unwrap_or_else(|| env::var("TATBOT_ROS_PORT").unwrap_or_else(|_| "7450".into()))
    }

    /// Workspace as text inside double-quoted strings in the SDK and env templates.
    pub fn root_in_quotes(&self) -> String {
        let path = self.root_arg.strip_prefix("~/").unwrap_or(&self.root_arg);
        let escaped = quote_inside(path);
        if self.root_arg.starts_with("~/") {
            format!("$HOME/{escaped}")
        } else {
            escaped
        }
    }

    pub fn host(&self, script: &str, tty: bool) -> Vec<String> {
        if let Some(ssh) = self.ssh.as_deref() {
            let mut args = vec!["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"];
            if tty {
                args.push("-t")
            }
            args.extend([ssh, script]);
            args.into_iter().map(String::from).collect()
        } else {
            vec!["bash".into(), "-lc".into(), script.into()]
        }
    }

    pub fn shell(&self, script: &str, tty: bool) -> Vec<String> {
        if self.lane.is_some() {
            self.host(
                &format!(
                    "{}/repo/containers/ros-sim/run.sh exec {}{} {}",
                    self.root,
                    if tty { "--tty " } else { "" },
                    self.root,
                    shell_quote(script)
                ),
                tty,
            )
        } else {
            self.host(script, tty)
        }
    }

    pub fn in_env(&self, command: &str) -> String {
        format!("source {}/env.sh && {command}", self.root)
    }

    pub fn reachable(&self, r: &Runner) -> Result<()> {
        if let Some(ssh) = &self.ssh
            && !r.ctx.dry_run
        {
            let p = r.capture(&self.host("true", false), None)?;
            if !p.status.success() {
                return Err((
                    EXIT_HW_UNREACHABLE,
                    format!("{} ({ssh}) is unreachable: {}", self.node, tail(&p.stderr)),
                ));
            }
        }
        Ok(())
    }
}

pub(super) fn tail(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let s = text.trim();
    s[s.char_indices().rev().nth(299).map(|(i, _)| i).unwrap_or(0)..].to_owned()
}
fn error(e: io::Error) -> Failure {
    (EXIT_TOOL_FAILED, e.to_string())
}

pub(super) struct Runner<'a> {
    pub ctx: &'a Ctx,
    pub out: &'a mut dyn Write,
    pub err: &'a mut dyn Write,
    pub env: &'a BTreeMap<String, String>,
    pub launch: Launch,
    pub log: Option<crate::runlog::RunLog>,
}

impl Runner<'_> {
    pub fn command(&self, argv: &[String]) -> Command {
        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..])
            .envs(self.env)
            .current_dir(&self.ctx.repo);
        cmd
    }

    pub fn say(&mut self, text: &str) {
        if let Some(log) = &self.log {
            log.say(text);
        }
        let _ = writeln!(self.out, "{text}");
        let _ = self.out.flush();
    }
    pub fn announce(&mut self, label: &str, argv: &[String]) {
        self.say(&format!("[{label}] {}", shell_join(argv)))
    }

    pub fn exec(&mut self, t: &Target, argv: &[String]) -> Result<i32> {
        self.announce(&t.node, argv);
        if self.ctx.dry_run {
            return Ok(0);
        }
        t.reachable(self)?;
        (self.launch)(&mut self.command(argv))
            .map(|status| status.code().unwrap_or(EXIT_TOOL_FAILED))
            .map_err(error)
    }

    // Probe results need stderr kept separate from JSON. Send stdin concurrently
    // so that a peer streaming diagnostics while reading cannot fill both pipes.
    pub fn capture(&self, argv: &[String], input: Option<&[u8]>) -> Result<Output> {
        assert!(!self.ctx.dry_run);
        let mut child = self
            .command(argv)
            .stdin(if input.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(error)?;
        let stdin = child.stdin.take();
        thread::scope(|s| {
            let write = s.spawn(move || match (stdin, input) {
                (Some(mut sink), Some(data)) => sink.write_all(data),
                _ => Ok(()),
            });
            let result = child.wait_with_output().map_err(error)?;
            if result.status.success() {
                write.join().unwrap().map_err(error)?
            }
            Ok(result)
        })
    }

    pub fn capture_within(
        &self,
        argv: &[String],
        input: Option<&[u8]>,
        limit: Duration,
    ) -> Result<Output> {
        assert!(!self.ctx.dry_run);
        let mut cmd = self.command(argv);
        cmd.stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let mut child = cmd.spawn().map_err(error)?;
        let stdin = child.stdin.take();
        let mut stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        let deadline = Instant::now() + limit;
        let out_done = AtomicBool::new(false);
        let err_done = AtomicBool::new(false);
        let (status, out_bytes, err_bytes, write_res, timed_out) = thread::scope(|s| {
            let write = s.spawn(move || match (stdin, input) {
                (Some(mut sink), Some(data)) => sink.write_all(data),
                _ => Ok(()),
            });
            let out_flag = &out_done;
            let read_out = s.spawn(move || {
                let mut buf = Vec::new();
                let _ = stdout.read_to_end(&mut buf);
                out_flag.store(true, Ordering::Release);
                buf
            });
            let err_flag = &err_done;
            let read_err = s.spawn(move || {
                let mut buf = Vec::new();
                let _ = stderr.read_to_end(&mut buf);
                err_flag.store(true, Ordering::Release);
                buf
            });
            let mut timed_out = false;
            // Keep the child unreaped until both pipes reach EOF so its process
            // group id cannot be recycled before a timeout SIGKILL reaches
            // background descendants holding stdout/stderr open.
            let status = loop {
                if out_done.load(Ordering::Acquire)
                    && err_done.load(Ordering::Acquire)
                    && let Some(st) = child.try_wait().map_err(error)?
                {
                    break st;
                }
                let now = Instant::now();
                if now >= deadline {
                    timed_out = true;
                    #[cfg(unix)]
                    unsafe {
                        libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL);
                    }
                    let _ = child.kill();
                    break child.wait().map_err(error)?;
                }
                thread::sleep((deadline - now).min(Duration::from_millis(10)));
            };
            let out_bytes = read_out.join().unwrap();
            let err_bytes = read_err.join().unwrap();
            let write_res = write.join().unwrap();
            Ok::<_, Failure>((status, out_bytes, err_bytes, write_res, timed_out))
        })?;
        if timed_out {
            return Err((
                EXIT_HW_UNREACHABLE,
                format!("timed out after {:.1}s", limit.as_secs_f64()),
            ));
        }
        if status.success() {
            write_res.map_err(error)?;
        }
        Ok(Output {
            status,
            stdout: out_bytes,
            stderr: err_bytes,
        })
    }

    pub fn step(
        &mut self,
        label: &str,
        argv: &[String],
        input: Option<&[u8]>,
        capture: bool,
    ) -> Result<String> {
        self.checked_step(label, self.command(argv), input, capture)
    }

    pub fn checked_step(
        &mut self,
        label: &str,
        cmd: Command,
        input: Option<&[u8]>,
        capture: bool,
    ) -> Result<String> {
        let (code, output) = self.run_step(label, cmd, input, capture)?;
        if code != 0 {
            return Err((code, format!("{label} failed (exit {code})")));
        }
        Ok(output)
    }

    // Some tools report a structured reason alongside a non-zero status.
    pub fn step_result(
        &mut self,
        label: &str,
        argv: &[String],
        input: Option<&[u8]>,
        capture: bool,
    ) -> Result<(i32, String)> {
        self.run_step(label, self.command(argv), input, capture)
    }

    fn run_step(
        &mut self,
        label: &str,
        mut cmd: Command,
        input: Option<&[u8]>,
        capture: bool,
    ) -> Result<(i32, String)> {
        let argv = std::iter::once(cmd.get_program())
            .chain(cmd.get_args())
            .map(|s| s.to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        self.announce(label, &argv);
        if self.ctx.dry_run {
            return Ok((0, String::new()));
        }
        let started = std::time::Instant::now();
        let (reader, writer) = io::pipe().map_err(error)?;
        let mut child = cmd
            .stdin(if input.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(writer.try_clone().map_err(error)?)
            .stderr(writer)
            .spawn()
            .map_err(error)?;
        // Command retains the configured writers so it can spawn again.
        // Close our copies before waiting for EOF from the child.
        drop(cmd);
        let stdin = child.stdin.take();
        let mut output = String::new();
        let (code, incomplete) = thread::scope(|s| -> Result<_> {
            let write = s.spawn(move || match (stdin, input) {
                (Some(mut sink), Some(data)) => sink.write_all(data),
                _ => Ok(()),
            });
            let mut reader = io::BufReader::new(reader);
            let mut line = Vec::new();
            while reader.read_until(b'\n', &mut line).map_err(error)? != 0 {
                let text = String::from_utf8_lossy(&line);
                if !capture {
                    self.say(text.trim_end_matches(['\n', '\r']))
                }
                output.push_str(&text);
                line.clear();
            }
            let code = child
                .wait()
                .map_err(error)?
                .code()
                .unwrap_or(EXIT_TOOL_FAILED);
            Ok((code, write.join().unwrap().is_err()))
        })?;
        if let Some(log) = &mut self.log {
            log.event("step",serde_json::json!({"label":label,"exit_code":if incomplete&&code==0{1}else{code},"duration_s":started.elapsed().as_millis() as f64/1000.}));
        }
        if code == 255 && matches!(argv[0].as_str(), "ssh" | "rsync" | "scp") {
            return Err((
                EXIT_HW_UNREACHABLE,
                format!("{label}: {} could not reach the node (exit 255)", argv[0]),
            ));
        }
        if code == 0 && incomplete {
            return Err((
                EXIT_TOOL_FAILED,
                format!("{label}: child closed stdin before the input could be written"),
            ));
        }
        Ok((code, output))
    }
}

pub(super) fn quote_inside(path: &str) -> String {
    path.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('$', "\\$")
        .replace('`', "\\`")
}
