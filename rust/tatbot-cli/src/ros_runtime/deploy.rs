//! Synchronize the tracked ROS source and rebuild only affected packages.
//! A pending record survives interruption, including build-type migrations.
use super::{Failure, Result, Runner, Target, session, stack, status};
use crate::{EXIT_TOOL_FAILED, EXIT_USAGE, gates, nodes::shell_quote};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, path::Path, process::Command, sync::LazyLock, time::Instant};
type Names = BTreeSet<String>;

#[derive(Deserialize)]
struct Pins {
    opencv: String,
    apriltag: String,
    rerun: String,
    pyarrow: String,
}
#[derive(Deserialize)]
struct Spec {
    tracked: Vec<String>,
    sim_tracked: Vec<String>,
    sync: Vec<String>,
    pins: Pins,
}
static SPEC: LazyLock<Spec> =
    LazyLock::new(|| serde_json::from_str(include_str!("../ros_deploy.json")).unwrap());

const ROUTER: &str = "tatbot-ros-router.service";
const STACK: &str = "tatbot-ros.service";
const LIGHT: &str = "tatbot-light.service";

fn error(e: impl std::fmt::Display) -> Failure {
    (EXIT_TOOL_FAILED, e.to_string())
}

fn git(repo: &Path, args: &[&str], dirs: &[String]) -> Result<String> {
    let p = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .args(dirs)
        .output()
        .map_err(error)?;
    if !p.status.success() {
        return Err(error(String::from_utf8_lossy(&p.stderr).trim()));
    }
    String::from_utf8(p.stdout).map_err(error)
}

fn filter(repo: &Path, dirs: &[String]) -> Result<(String, usize)> {
    let raw = git(repo, &["ls-files", "-z", "--"], dirs)?;
    let mut parents = Names::new();
    let mut files: Vec<&str> = raw
        .split('\0')
        .filter(|path| !path.is_empty() && repo.join(path).is_file())
        .collect();
    // An empty source manifest must never be used with --delete-excluded.
    if files.is_empty() {
        return Err(error("no tracked ROS sources to sync"));
    }
    files.sort_unstable();
    for file in &files {
        if file.contains(['\n', '\r']) {
            return Err(error("unexpected newline in a tracked path"));
        }
        for (slash, _) in file.match_indices('/') {
            parents.insert(file[..slash].into());
        }
    }
    let mut lines = String::new();
    for path in parents {
        lines += &format!("+ /{path}/\n")
    }
    for path in &files {
        lines += &format!("+ /{path}\n")
    }
    lines += "- *\n";
    Ok((lines, files.len()))
}

fn sync(r: &mut Runner, t: &Target, dirs: &[String]) -> Result<String> {
    let mut argv = SPEC.sync.clone();
    argv.extend([
        "--filter=P /config/palette_load.yaml".into(),
        "--exclude=/config/palette_load.yaml".into(),
        "--filter=P /rust/target/cli-bootstrap-private/***".into(),
        "--filter=P /rust/target/cli-bootstrap-public/***".into(),
        "--exclude=/rust/target/".into(),
    ]);
    let path = if r.ctx.dry_run {
        r.say(&format!(
            "# the tracked files under {} (git ls-files), as an rsync include filter",
            dirs.join(", ")
        ));
        "<tracked-files filter>".into()
    } else {
        let (lines, count) = filter(&r.ctx.repo, dirs)?;
        r.say(&format!(
            "# {count} tracked files under {}",
            dirs.join(", ")
        ));
        let file = r
            .log
            .as_ref()
            .ok_or_else(|| error("no ROS deploy log"))?
            .dir
            .join("tracked.rsync-filter");
        fs::write(&file, lines).map_err(error)?;
        file.display().to_string()
    };
    argv.extend([
        format!("--filter=merge {path}"),
        format!("{}/", r.ctx.repo.display()),
        t.dest("repo/"),
    ]);
    r.step("sync", &argv, None, true)
}

fn is_itemized_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    if trimmed.starts_with("*deleting ") {
        return true;
    }
    let bytes = trimmed.as_bytes();
    bytes.len() > 12
        && matches!(bytes[0], b'<' | b'>' | b'c' | b'h' | b'.')
        && matches!(bytes[1], b'f' | b'd' | b'L' | b'D' | b'S')
        && bytes[11] == b' '
}

fn changed_path_count(lines: &str) -> usize {
    lines.lines().filter(|line| is_itemized_line(line)).count()
}

fn changed_packages(lines: &str) -> Names {
    let mut changed = Names::new();
    for line in lines.lines() {
        let Some((mode, path)) = line.split_once(' ') else {
            continue;
        };
        let trimmed = path.trim();
        if mode.starts_with(".d")
            || trimmed.contains("__pycache__")
            || trimmed.contains(".pytest_cache")
        {
            continue;
        }
        if let Some((pkg, _)) = trimmed
            .strip_prefix("ros/")
            .and_then(|s| s.split_once('/'))
        {
            changed.insert(pkg.into());
        } else if trimmed.starts_with("urdf/meshes/") && !trimmed.ends_with('/') {
            // tatbot_motion compiles collision hulls from urdf/meshes/ during CMake configure/build.
            changed.insert("tatbot_motion".into());
        }
    }
    changed
}

fn resolve_buildable(repo: &Path, mut packages: Names) -> Result<(Names, Vec<String>)> {
    let root = repo.join("ros");
    if packages.remove("cmake") {
        for path in fs::read_dir(&root).map_err(error)?.flatten() {
            let source = path.path().join("CMakeLists.txt");
            if source.is_file()
                && fs::read_to_string(source)
                    .map_err(error)?
                    .contains("../cmake/")
            {
                packages.insert(path.file_name().to_string_lossy().into_owned());
            }
        }
    }
    let mut result = Names::new();
    let mut missing = Vec::new();
    for name in packages {
        let pkg = root.join(&name);
        if pkg.join("COLCON_IGNORE").exists() {
            continue;
        }
        if pkg.join("package.xml").is_file() {
            result.insert(name);
        } else {
            missing.push(name);
        }
    }
    Ok((result, missing))
}

fn buildable(r: &mut Runner, packages: Names) -> Result<Names> {
    let (result, missing) = resolve_buildable(&r.ctx.repo, packages)?;
    for name in missing {
        r.say(&format!("# {name} is gone from ros/: its build and install stay until `tatbot ros deploy --clean`"))
    }
    Ok(result)
}

fn colcon(t: &Target, select: &str) -> String {
    let root = &t.root;
    if t.lane.is_some() {
        return format!("{root}/repo/containers/ros-sim/run.sh build {root} {select}")
            .trim_end()
            .into();
    }
    format!(
        "source /opt/ros/jazzy/setup.bash && cd {root} && colcon build --base-paths repo/ros --build-base build --install-base install --symlink-install {select}--event-handlers console_direct- --cmake-args -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_BASE_DIR={root}/deps -DPython3_EXECUTABLE=/usr/bin/python3 && source {root}/env.sh && /usr/bin/python3 repo/ros/tatbot_bringup/scripts/check_native.py install"
    )
}

fn install_sdks(r: &mut Runner, t: &Target) -> Result<()> {
    if t.lane.is_some() {
        return Ok(());
    }
    let pins = &SPEC.pins;
    let root = t.root_in_quotes();
    let opencv = pins.opencv.rsplit_once('.').unwrap().0;
    let tag = &pins.apriltag;
    let rerun = &pins.rerun;
    let pyarrow = &pins.pyarrow;
    let rows = [
        (
            "opencv",
            format!("opencv: {opencv}"),
            format!("OpenCV {opencv}"),
            format!("import cv2; assert cv2.__version__ == '{opencv}'"),
            format!("opencv-python-headless=={}", pins.opencv),
            20,
            "the stack reads markers with the distribution's older OpenCV until a deploy installs it",
        ),
        (
            "apriltag",
            format!("apriltag: {tag}"),
            format!("pupil-apriltags {tag}"),
            "from pupil_apriltags import Detector; Detector(families='tag36h11')".into(),
            format!("pupil-apriltags=={tag}"),
            60,
            "wrist decode falls back to OpenCV ArUco until a deploy installs it",
        ),
        (
            "rerun-sdk",
            "rerun-sdk:".into(),
            "rerun-sdk".into(),
            format!(
                "import pyarrow, rerun; assert (rerun.__version__, pyarrow.__version__) == ('{rerun}', '{pyarrow}')"
            ),
            format!("rerun-sdk=={rerun} pyarrow=={pyarrow}"),
            20,
            "the Rerun bridge will not start until a deploy installs it",
        ),
    ];
    for (name, summary, warn, test, packages, timeout, hint) in rows {
        if name == "rerun-sdk" && !t.production {
            continue;
        }
        let sdk = format!("{root}/{name}");
        let path = if name == "rerun-sdk" {
            format!("{sdk}:{sdk}/rerun_sdk")
        } else {
            sdk.clone()
        };
        let check = format!(r#"PYTHONPATH="{path}" /usr/bin/python3 -c "{test}""#);
        let script = format!(
            r#"{{ {check} 2>/dev/null && echo "{summary} present in {sdk}"; }} || {{ rm -rf "{sdk}" && /usr/bin/python3 -m pip install --quiet --no-deps --retries 1 --timeout {timeout} --target "{sdk}" {packages} && {check} && echo "{summary} installed in {sdk}"; }} || echo "WARNING: {warn} is not installed in {sdk} (offline?): {hint}""#
        );
        r.step(name, &t.shell(&script, false), None, false)?;
    }
    Ok(())
}

fn stop_for_rebuild(r: &mut Runner, t: &Target, why: &str) -> Result<()> {
    if r.ctx.dry_run
        || !r
            .capture(&t.shell(&status::stack_up(t), false), None)?
            .status
            .success()
    {
        return Ok(());
    }
    session::busy(r, t, "")?;
    r.say(&format!("# {why}: landing and stopping the running stack first; `tatbot ros up` (same flags) starts the new build"));
    stack::down(r, t, &json!({}))?;
    Ok(())
}

fn packages(words: &Names) -> String {
    words
        .iter()
        .map(|name| shell_quote(name))
        .collect::<Vec<_>>()
        .join(" ")
}

fn pending(text: &str) -> (bool, Names, Names) {
    let mut installed = false;
    let mut waiting = Names::new();
    let mut migrated = Names::new();
    for word in text.split_whitespace() {
        if word == "installed" {
            installed = true
        } else if let Some(name) = word.strip_prefix("migrated:") {
            if !name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
                migrated.insert(name.into());
            }
        } else {
            waiting.insert(word.into());
        }
    }
    (installed, waiting, migrated)
}

fn build(r: &mut Runner, t: &Target, clean: bool, mut changed: Names) -> Result<()> {
    let root = &t.root;
    if clean {
        stop_for_rebuild(
            r,
            t,
            "a clean build deletes the install the stack runs from",
        )?;
        r.step(
            "clean",
            &t.host(
                &format!("rm -rf {root}/build {root}/install {root}/log"),
                false,
            ),
            None,
            false,
        )?;
    }
    if r.ctx.dry_run {
        r.say("# build: every package on the first build or with --clean, else the packages rsync changed and those above them (--packages-above); none when no ros/ file changed. A running stack is landed and stopped first when the build includes tatbot_interfaces, a build-type upgrade, or is clean (stop_for_rebuild)");
        r.step("build", &t.host(&colcon(t, ""), false), None, false)?;
        return Ok(());
    }
    let raw = t.root_in_quotes();
    let probe = format!(
        r#"test -f {root}/install/setup.bash && echo installed; for d in {root}/repo/ros/*; do p=$(basename "$d"); test ! -f "$d/COLCON_IGNORE" && test -f "$d/CMakeLists.txt" && ( (test -d "{raw}/build/$p" && test ! -f "{raw}/build/$p/CMakeCache.txt") || (test -d "{raw}/install/$p" && test ! -d "{raw}/install/$p/share/$p/cmake") ) && echo "migrated:$p"; done; cat {root}/.build-pending 2>/dev/null; true"#
    );
    let (installed, waiting, migrated) =
        pending(&r.step("probe", &t.host(&probe, false), None, true)?);
    let first = clean || !installed || waiting.contains("ALL");
    changed.extend(waiting);
    changed.extend(migrated.iter().cloned());
    if !first && changed.is_empty() {
        r.say("# build: no ros/ package changed; nothing to build");
        return Ok(());
    }
    if changed.contains("tatbot_interfaces") || changed.contains("ALL") {
        stop_for_rebuild(
            r,
            t,
            "the build includes tatbot_interfaces, after which no client of this install hears the running stack (rmw_zenoh keys topics by type hash)",
        )?;
    } else if !clean && !migrated.is_empty() {
        let names = migrated.iter().cloned().collect::<Vec<_>>().join(", ");
        stop_for_rebuild(
            r,
            t,
            &format!(
                "build-type upgrade (ament_python -> ament_cmake) for {names} replaces stale Python-only build/install directories"
            ),
        )?;
    }
    let remove = if !clean && !migrated.is_empty() {
        let paths = migrated
            .iter()
            .map(|name| format!("{root}/build/{name} {root}/install/{name}"))
            .collect::<Vec<_>>()
            .join(" ");
        format!("rm -rf {paths} && ")
    } else {
        String::new()
    };
    let names = if first {
        "ALL".into()
    } else {
        packages(&changed)
    };
    let select = if first {
        String::new()
    } else {
        format!("--packages-above {names} ")
    };
    let command = format!(
        "echo {names} > {root}/.build-pending && {remove}{} && rm -f {root}/.build-pending",
        colcon(t, &select)
    );
    r.step("build", &t.host(&command, false), None, false)?;
    Ok(())
}

/// A symlink install keeps a link to every source file a deploy has since deleted, and code that
/// hashes an installed package (the program compiler) fails on it. A lane's links resolve only in
/// its container, so from here they would all look dead.
fn prune_dead_links(r: &mut Runner, t: &Target) -> Result<()> {
    if t.lane.is_none() {
        let find = format!("find {}/install -xtype l -print -delete", t.root);
        r.step("dead links", &t.host(&find, false), None, false)?;
    }
    Ok(())
}

fn render(t: &Target, unit: &str) -> String {
    format!(
        r#"sed -e "s|@USER@|$USER|g" -e "s|@HOME@|$HOME|g" {}/repo/ros/tatbot_bringup/systemd/{unit}.in | sudo tee /etc/systemd/system/{unit} >/dev/null"#,
        t.root
    )
}

fn services(r: &mut Runner, t: &Target, install: bool) -> Result<()> {
    if install {
        let render = [ROUTER, STACK, LIGHT]
            .map(|unit| render(t, unit))
            .join(" && ");
        let units = format!(
            "{render} && sudo systemctl daemon-reload && sudo systemctl enable {ROUTER} {LIGHT} && systemctl cat {STACK} | head -3"
        );
        r.step("units", &t.shell(&units, false), None, false)?;
        let udev = format!(
            "sudo install -m 644 {}/repo/config/udev/99-tatbot-estop.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger --subsystem-match=tty && (ls -l /dev/tatbot-estop 2>/dev/null || echo 'no /dev/tatbot-estop yet: plug the Pico in')",
            t.root
        );
        r.step("udev", &t.shell(&udev, false), None, false)?;
        if !t.production {
            r.say(&format!(
                "# note: the installed units run ~/tatbot-ros; up/down on {} use transient units",
                t.root_arg
            ))
        }
    }
    if t.production {
        let install = format!(
            "{} && sudo systemctl daemon-reload && sudo systemctl enable {LIGHT}",
            render(t, LIGHT)
        );
        let script = format!(
            "test -f /etc/systemd/system/{LIGHT} || {{ {install}; }}; sudo systemctl restart {LIGHT}; sleep 1; echo \"{LIGHT} $(systemctl is-active {LIGHT})\""
        );
        r.step("light", &t.shell(&script, false), None, false)?;
    }
    Ok(())
}

fn user_files(r: &mut Runner, t: &Target) -> Result<()> {
    let load = "config/palette_load.yaml";
    let args = [
        "rsync".into(),
        "-a".into(),
        "--ignore-existing".into(),
        r.ctx.repo_path(load),
        t.dest(&format!("repo/{load}")),
    ];
    r.step("palette load", &args, None, false)?;
    let registrations = gates::expand_tilde("~/tatbot-logs/vision");
    let mut files: Vec<_> = fs::read_dir(&registrations)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            name.starts_with("arm-registration-") && name.ends_with("-current.json")
        })
        .map(|e| e.path().display().to_string())
        .collect();
    if files.is_empty() {
        r.say(&format!(
            "# no adopted registrations in {}: each arm hangs at its nominal URDF mount",
            registrations.display()
        ))
    } else {
        files.sort_unstable();
        let mut args = vec!["rsync".into(), "-a".into(), "--update".into()];
        args.extend(files);
        args.push(t.dest("calib/"));
        r.step("calib", &args, None, false)?;
    }
    Ok(())
}

fn caller_arch() -> &'static str {
    std::env::consts::ARCH
}

fn verify_local_bin(repo: &Path, bin: &Path, id: &crate::cli_identity::Identity) -> bool {
    if !bin.is_file() {
        return false;
    }
    let want = format!("tatbot-cli-fresh:{}:{}", id.flavor, id.digest);
    Command::new(bin)
        .arg("--version")
        .env("TATBOT_CLI_VERIFY_REPO", repo)
        .env_remove("TATBOT_CLI_PRINT_FLAVOR")
        .env_remove("TATBOT_CLI_PRINT_IDENTITY")
        .output()
        .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == want)
}

fn find_verified_caller_bin(
    repo: &Path,
    id: &crate::cli_identity::Identity,
) -> Option<std::path::PathBuf> {
    let mut candidates = Vec::new();
    if let Some(ext_root) =
        std::env::var_os("TATBOT_CLI_BOOTSTRAP_ROOT").filter(|s| !s.is_empty())
    {
        candidates.push(
            std::path::PathBuf::from(ext_root)
                .join(format!("cli-bootstrap-{}/debug/tatbot-cli", id.flavor)),
        );
    }
    let target = repo.join("rust/target");
    candidates.extend([
        target.join("release/tatbot-cli"),
        target.join(format!("cli-bootstrap-{}/debug/tatbot-cli", id.flavor)),
        target.join("debug/tatbot-cli"),
    ]);
    if let Ok(exe) = std::env::current_exe()
        && !candidates.contains(&exe)
    {
        candidates.push(exe);
    }
    candidates
        .into_iter()
        .find(|cand| verify_local_bin(repo, cand, id))
}

fn stage_cli(r: &mut Runner, t: &Target, no_build: bool) -> Result<()> {
    let repo = &r.ctx.repo;
    if !repo.join("rust/tatbot-cli/Cargo.toml").is_file() {
        return Ok(());
    }
    let id = crate::cli_identity::compute(repo).map_err(error)?;
    if r.ctx.dry_run {
        if no_build {
            r.say(&format!(
                "# cli: --no-build: reuse a matching staged native CLI ({}) on {} or stage caller's existing matching binary on same-arch targets without running cargo",
                id.flavor, t.node
            ));
        } else {
            r.say(&format!(
                "# cli: verify native CLI ({}) on {}; stage caller's matching binary on same-arch targets, or run target-side locked bootstrap on cross-arch targets",
                id.flavor, t.node
            ));
        }
        return Ok(());
    }

    let raw = t.root_in_quotes();
    // Explicitly clear TATBOT_CLI_BOOTSTRAP_ROOT on every target probe, build, and
    // verification so a same-host caller's external bootstrap root can never mask a
    // missing or stale executable inside the target checkout.
    let probe = format!(
        "env -u TATBOT_CLI_BOOTSTRAP_ROOT TATBOT_CLI_BOOTSTRAP=0 \"{raw}/repo/scripts/tatbot\" --version >/dev/null 2>&1"
    );
    if r.capture(&t.host(&probe, false), None)?.status.success() {
        r.say(&format!(
            "# cli: {} already holds a matching {} native CLI ({:.12})",
            t.node, id.flavor, id.digest
        ));
        return Ok(());
    }

    let target_arch = r
        .step("cli architecture", &t.host("uname -m", false), None, true)?
        .trim()
        .lines()
        .next_back() // a login shell may print first
        .unwrap_or_default()
        .to_owned();
    let host_arch = caller_arch();
    let boot_rel = format!("rust/target/cli-bootstrap-{}", id.flavor);
    let stamp_remote = format!("\"{raw}/repo/{boot_rel}/.built-stamp\"");

    if target_arch != host_arch {
        // Never copy a mismatched host binary onto a cross-architecture target.
        r.step(
            "cli invalidate",
            &t.host(&format!("rm -f {stamp_remote}"), false),
            None,
            false,
        )?;
        if no_build {
            r.say(&format!(
                "# cli: --no-build: target arch ({target_arch}) differs from caller ({host_arch}); skipped target-side native CLI build"
            ));
            return Ok(());
        }
        r.say(&format!(
            "# cli: target arch ({target_arch}) differs from caller ({host_arch}); building native CLI on {}",
            t.node
        ));
        r.step(
            "cli build (target)",
            &t.host(
                &format!("env -u TATBOT_CLI_BOOTSTRAP_ROOT \"{raw}/repo/scripts/tatbot\" --version"),
                false,
            ),
            None,
            false,
        )?;
        r.step(
            "cli verify",
            &t.host(
                &format!(
                    "env -u TATBOT_CLI_BOOTSTRAP_ROOT TATBOT_CLI_BOOTSTRAP=0 \"{raw}/repo/scripts/tatbot\" --version"
                ),
                false,
            ),
            None,
            false,
        )?;
        return Ok(());
    }

    let caller_bin = match find_verified_caller_bin(repo, &id) {
        Some(bin) => bin,
        None if no_build => {
            r.step(
                "cli invalidate",
                &t.host(&format!("rm -f {stamp_remote}"), false),
                None,
                false,
            )?;
            r.say(&format!(
                "# cli: --no-build: no matching {} native CLI binary on caller to stage; run `tatbot ros deploy` (without --no-build) to build",
                id.flavor
            ));
            return Ok(());
        }
        None => {
            r.step(
                "cli build (local)",
                &[
                    r.ctx.repo_path("scripts/tatbot"),
                    "--version".into(),
                ],
                None,
                false,
            )?;
            find_verified_caller_bin(repo, &id).ok_or_else(|| {
                error("local native CLI bootstrap succeeded but no verified binary matched checkout identity")
            })?
        }
    };

    let debug_remote = format!("\"{raw}/repo/{boot_rel}/debug\"");
    r.step(
        "cli stage dir",
        &t.host(
            &format!("mkdir -p {debug_remote} && rm -f {stamp_remote}"),
            false,
        ),
        None,
        false,
    )?;
    let stage_rel = format!("repo/{boot_rel}/debug/tatbot-cli.staging");
    if let Err(err) = r.step(
        "cli stage",
        &[
            "rsync".into(),
            "-a".into(),
            "--no-times".into(),
            caller_bin.display().to_string(),
            t.dest(&stage_rel),
        ],
        None,
        false,
    ) {
        let _ = r.capture(
            &t.host(
                &format!("rm -f \"{raw}/repo/{boot_rel}/debug/tatbot-cli.staging\""),
                false,
            ),
            None,
        );
        return Err(err);
    }
    let want_fresh = format!("tatbot-cli-fresh:{}:{}", id.flavor, id.digest);
    let stamp_text = format!("{} {}", id.flavor, id.digest);
    let activate = format!(
        concat!(
            "bin=\"{raw}/repo/{boot_rel}/debug/tatbot-cli\"; ",
            "stg=\"$bin.staging\"; ",
            "stamp=\"{raw}/repo/{boot_rel}/.built-stamp\"; ",
            "tmp=\"$stamp.$$.tmp\"; ",
            "mv -f \"$stg\" \"$bin\" && ",
            "chmod 755 \"$bin\" && ",
            "got=$(TATBOT_CLI_VERIFY_REPO=\"{raw}/repo\" \"$bin\" --version 2>/dev/null) && ",
            "[ \"$got\" = {want_fresh} ] && ",
            "printf '%s\\n' {stamp_text} > \"$tmp\" && ",
            "mv -f \"$tmp\" \"$stamp\" && ",
            "env -u TATBOT_CLI_BOOTSTRAP_ROOT TATBOT_CLI_BOOTSTRAP=0 \"{raw}/repo/scripts/tatbot\" --version || ",
            "{{ rm -f \"$stg\" \"$bin\" \"$tmp\" \"$stamp\"; exit 1; }}"
        ),
        raw = raw,
        boot_rel = boot_rel,
        want_fresh = shell_quote(&want_fresh),
        stamp_text = shell_quote(&stamp_text),
    );
    r.step("cli verify", &t.host(&activate, false), None, false)?;
    Ok(())
}

pub(super) fn run(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    let started = Instant::now();
    let mut dirs = SPEC.tracked.clone();
    let lane = if let Some(id) = t.lane {
        if ns["units"] == true {
            return Err((
                EXIT_USAGE,
                "a sim lane runs in its container: it has no units to install".into(),
            ));
        }
        dirs.extend(SPEC.sim_tracked.clone());
        format!(", sim lane {id}, built in containers/ros-sim")
    } else {
        String::new()
    };
    let domain = t.domain();
    let port = t.port();
    let root = &t.root;
    let repo = &r.ctx.repo;
    let owner = format!("{}:{}", t.node, t.root_arg);
    r.say(&format!(
        "# deploy {} -> {owner} (domain {domain}, router port {port}){lane}",
        repo.display()
    ));
    // `tatbot sim2 run` points its lanes at one build: a deploy makes a lane its own workspace again.
    r.step(
        "dirs",
        &t.host(
            &format!(
                "for d in repo install; do [ ! -L {root}/$d ] || rm {root}/$d; done; \
                 mkdir -p {root}/repo/config {root}/calib {root}/inbox {root}/deps"
            ),
            false,
        ),
        None,
        false,
    )?;
    let lines = sync(r, t, &dirs)?;
    let changed = buildable(r, changed_packages(&lines))?;
    if r.ctx.dry_run {
        r.say("# changed: (from rsync --itemize-changes)")
    } else {
        let count = changed_path_count(&lines);
        let names = if changed.is_empty() {
            "none".into()
        } else {
            changed.iter().cloned().collect::<Vec<_>>().join(", ")
        };
        r.say(&format!("# changed: {count} paths; ros packages: {names}"))
    }
    if r.ctx.dry_run || !changed.is_empty() {
        let names = if r.ctx.dry_run {
            "<changed packages>".into()
        } else {
            packages(&changed)
        };
        r.step(
            "pending",
            &t.host(
                &format!("printf '%s\\n' {names} >> {root}/.build-pending"),
                false,
            ),
            None,
            false,
        )?;
    }
    user_files(r, t)?;
    let revision = if r.ctx.dry_run {
        "<git rev-parse HEAD> dirty=<0|1>".into()
    } else {
        let sha = git(repo, &["rev-parse", "HEAD"], &[])?;
        let status = git(repo, &["status", "--porcelain", "--"], &dirs)?;
        format!(
            "{}\ndirty={}\n",
            sha.trim(),
            u8::from(!status.trim().is_empty())
        )
    };
    let revision_line = revision.split_whitespace().collect::<Vec<_>>().join(" ");
    r.say(&format!(
        "# REVISION {revision_line}; env.sh from env.sh.in (domain {domain}, port {port}), on stdin"
    ));
    r.step(
        "revision",
        &t.host(&format!("cat > {root}/repo/REVISION"), false),
        Some(revision.as_bytes()),
        false,
    )?;
    let template =
        fs::read_to_string(repo.join("ros/tatbot_bringup/scripts/env.sh.in")).map_err(error)?;
    let env = template
        .replace("@DOMAIN@", &shell_quote(&domain))
        .replace("@PORT@", &super::transport::quote_inside(&port))
        .replace("@ROOT@", &t.root_in_quotes());
    r.step(
        "env",
        &t.host(&format!("cat > {root}/env.sh"), false),
        Some(env.as_bytes()),
        false,
    )?;
    stage_cli(r, t, ns["no_build"] == true)?;
    install_sdks(r, t)?;
    if ns["no_build"] != true {
        build(r, t, ns["clean"] == true, changed)?;
        prune_dead_links(r, t)?;
    } else if !r.ctx.dry_run {
        r.say(&format!(
            "# --no-build: {}/.build-pending keeps the synced packages for the next deploy",
            t.root_arg
        ))
    }
    services(r, t, ns["units"] == true)?;
    r.say(&format!(
        "# deployed {:.12} to {owner} in {:.1} s",
        revision,
        started.elapsed().as_secs_f64()
    ));
    if !r.ctx.dry_run
        && r.capture(&t.shell(&status::stack_up(t), false), None)?
            .status
            .success()
    {
        r.say("# the stack is running the build it started with: `tatbot ros up` (same flags) loads this one")
    }
    Ok(0)
}
