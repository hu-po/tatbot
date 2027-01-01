#[path = "src/cli_identity.rs"]
mod cli_identity;

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(tatbot_private_nouns)");
    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set by Cargo"),
    );
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("tatbot-cli must live at <repo>/rust/tatbot-cli");

    let identity = cli_identity::compute(repo_root)
        .unwrap_or_else(|err| panic!("failed to compute tatbot-cli content identity: {err}"));

    for rel in &identity.watched_dirs {
        println!(
            "cargo:rerun-if-changed={}",
            repo_root.join(rel).display()
        );
    }
    for rel in &identity.watched_files {
        println!(
            "cargo:rerun-if-changed={}",
            repo_root.join(rel).display()
        );
    }
    // Cargo treats a non-existent rerun-if-changed path as always dirty, so watch
    // config/ only when optional config/ros-lanes.json is absent (when present it
    // is already included in identity.watched_files above).
    let lanes = repo_root.join("config/ros-lanes.json");
    if !lanes.exists() && repo_root.join("config").is_dir() {
        println!(
            "cargo:rerun-if-changed={}",
            repo_root.join("config").display()
        );
    }
    println!("cargo:rustc-env=TATBOT_CLI_INPUT_DIGEST={}", identity.digest);
    if identity.flavor == "private" {
        println!("cargo:rustc-cfg=tatbot_private_nouns");
    }
}
