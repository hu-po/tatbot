//! Watch and embed `config/nodes.json` when present, falling back to
//! `config/examples/nodes.json` in checkouts such as the public export.

use std::{io::ErrorKind, path::PathBuf};

fn main() {
    let config = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../config");
    // Cargo checks the target's mtime. Watch the directory for additions and replacements.
    println!("cargo:rerun-if-changed={}", config.display());
    let deployment = config.join("nodes.json");
    let nodes = match deployment.symlink_metadata() {
        Err(e) if e.kind() == ErrorKind::NotFound => config.join("examples/nodes.json"),
        Err(e) => panic!("{}: {e}", deployment.display()),
        Ok(_) if deployment.is_file() => deployment,
        Ok(_) => panic!(
            "expected a regular fleet map file at {}",
            deployment.display()
        ),
    };
    println!("cargo:rerun-if-changed={}", nodes.display());
    println!("cargo:rustc-env=TATBOT_NODES_JSON={}", nodes.display());
}
