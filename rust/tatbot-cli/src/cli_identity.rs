//! Shared content-identity digest for the native CLI binary.
//!
//! Included by both `build.rs` (compile-time identity) and the `tatbot-cli`
//! crate (runtime verification under `TATBOT_CLI_VERIFY_REPO` and deploy-time
//! staging). Any missing required input or I/O error fails closed.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

const DOMAIN: &[u8] = b"tatbot-cli-identity/1\0";
const MAX_WALK_DEPTH: usize = 32;

const REQUIRED_FILES: &[&str] = &[
    "rust/Cargo.toml",
    "rust/Cargo.lock",
    "rust/tatbot-cli/Cargo.toml",
    "rust/tatbot-cli/build.rs",
];

const OPTIONAL_FILES: &[&str] = &["config/ros-lanes.json"];

/// Computed repository flavor (`"private"` or `"public"`), 64-char hex SHA-256
/// digest over the unambiguously framed sorted input table, and relative paths
/// of all hashed files and traversed directories (for Cargo `rerun-if-changed`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Identity {
    pub flavor: String,
    pub digest: String,
    pub watched_files: Vec<String>,
    pub watched_dirs: Vec<String>,
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn is_tracked_src_name(name: &str) -> bool {
    name == "Cargo.lock"
        || name.ends_with(".rs")
        || name.ends_with(".json")
        || name.ends_with(".toml")
        || name.ends_with(".sh.in")
}

fn read_regular_file(path: &Path, rel: &str) -> Result<Vec<u8>, String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot stat {rel}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("expected regular file at {rel}"));
    }
    fs::read(path).map_err(|e| format!("cannot read {rel}: {e}"))
}

fn walk_src(
    dir: &Path,
    rel_prefix: &str,
    depth: usize,
    entries: &mut BTreeMap<String, Vec<u8>>,
    dirs: &mut Vec<String>,
) -> Result<(), String> {
    if depth > MAX_WALK_DEPTH {
        return Err(format!("directory nesting exceeds limit at {rel_prefix}"));
    }
    let meta = fs::metadata(dir).map_err(|e| format!("cannot stat {rel_prefix}: {e}"))?;
    if !meta.is_dir() {
        return Err(format!("expected directory at {rel_prefix}"));
    }
    dirs.push(rel_prefix.to_owned());

    let mut children = Vec::new();
    let rd = fs::read_dir(dir).map_err(|e| format!("cannot read directory {rel_prefix}: {e}"))?;
    for item in rd {
        let entry = item.map_err(|e| format!("cannot read entry in {rel_prefix}: {e}"))?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| format!("non-UTF-8 path entry under {rel_prefix}"))?;
        children.push((name, entry.path()));
    }
    children.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, path) in children {
        let rel = format!("{rel_prefix}/{name}");
        let child_meta = fs::metadata(&path).map_err(|e| format!("cannot stat {rel}: {e}"))?;
        if child_meta.is_dir() {
            walk_src(&path, &rel, depth + 1, entries, dirs)?;
        } else if child_meta.is_file() {
            if is_tracked_src_name(&name) {
                let bytes = fs::read(&path).map_err(|e| format!("cannot read {rel}: {e}"))?;
                entries.insert(rel, bytes);
            }
        } else {
            return Err(format!("unsupported non-file entry at {rel}"));
        }
    }
    Ok(())
}

/// Compute the deterministic flavor and content digest for `repo_root`.
/// Fails closed on any missing required file, unreadable path, or non-UTF-8 name.
pub fn compute(repo_root: &Path) -> Result<Identity, String> {
    let mut entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut dirs: Vec<String> = Vec::new();

    for &rel in REQUIRED_FILES {
        let bytes = read_regular_file(&repo_root.join(rel), rel)?;
        entries.insert(rel.to_owned(), bytes);
    }

    let private_path = repo_root.join("rust/tatbot-cli/src/private_nouns.rs");
    let flavor = match fs::metadata(&private_path) {
        Ok(meta) if meta.is_file() => "private",
        Ok(_) => return Err("rust/tatbot-cli/src/private_nouns.rs is not a regular file".into()),
        Err(e) if e.kind() == ErrorKind::NotFound => "public",
        Err(e) => return Err(format!("cannot stat rust/tatbot-cli/src/private_nouns.rs: {e}")),
    };

    let src_before = entries.len();
    walk_src(
        &repo_root.join("rust/tatbot-cli/src"),
        "rust/tatbot-cli/src",
        0,
        &mut entries,
        &mut dirs,
    )?;
    if entries.len() == src_before {
        return Err("no CLI source files found under rust/tatbot-cli/src".into());
    }

    for &rel in OPTIONAL_FILES {
        let path = repo_root.join(rel);
        match fs::metadata(&path) {
            Ok(meta) if meta.is_file() => {
                let bytes = fs::read(&path).map_err(|e| format!("cannot read {rel}: {e}"))?;
                entries.insert(rel.to_owned(), bytes);
            }
            Ok(_) => return Err(format!("expected regular file at {rel}")),
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(format!("cannot stat {rel}: {e}")),
        }
    }

    let mut hasher = Sha256::new();
    hasher.update(DOMAIN);
    hasher.update((flavor.len() as u64).to_be_bytes());
    hasher.update(flavor.as_bytes());
    hasher.update((entries.len() as u64).to_be_bytes());
    for (rel, bytes) in &entries {
        hasher.update((rel.len() as u64).to_be_bytes());
        hasher.update(rel.as_bytes());
        hasher.update((bytes.len() as u64).to_be_bytes());
        hasher.update(bytes);
    }

    let digest = hex_encode(&hasher.finalize());
    let watched_files = entries.into_keys().collect();
    Ok(Identity {
        flavor: flavor.to_owned(),
        digest,
        watched_files,
        watched_dirs: dirs,
    })
}
