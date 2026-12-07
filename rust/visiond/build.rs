use std::{env, process::Command};

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8(output.stdout).ok()?.trim().to_owned())
}

fn main() {
    println!("cargo:rerun-if-env-changed=TATBOT_SOURCE_COMMIT");
    let branch = git(&["symbolic-ref", "--quiet", "HEAD"]);
    for git_path in std::iter::once("HEAD").chain(branch.as_deref()) {
        if let Some(path) = git(&["rev-parse", "--git-path", git_path]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    let commit = env::var("TATBOT_SOURCE_COMMIT").ok().or_else(|| git(&["rev-parse", "HEAD"]));
    println!(
        "cargo:rustc-env=TATBOT_BUILD_GIT_SHA={}",
        commit
            .as_deref()
            .filter(|value| !value.is_empty())
            .unwrap_or("unknown")
    );
}
