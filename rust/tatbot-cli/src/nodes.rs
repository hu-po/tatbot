use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::registry::{PREFER_LOCAL, Verb};

#[derive(Debug, Clone)]
pub struct NodeRecord {
    pub raw: Value,
    pub ssh: Option<String>,
    pub lan: Option<String>,
    pub arch: Option<String>,
    pub hostname: Option<String>,
    pub checkout: Option<String>,
    pub checkout_explicit_null: bool,
    pub note: Option<String>,
    pub roles: Vec<String>,
}

pub type NodeMap = BTreeMap<String, NodeRecord>;

pub(crate) fn load_document(repo: &Path) -> Value {
    let path = repo.join("config").join("nodes.json");
    let Ok(text) = fs::read_to_string(&path) else {
        return Value::Object(Default::default());
    };
    serde_json::from_str(&text).unwrap_or_else(|_| Value::Object(Default::default()))
}

pub fn load_nodes(repo: &Path) -> NodeMap {
    let doc = load_document(repo);
    let mut out = NodeMap::new();
    let Some(map) = doc.as_object() else {
        return out;
    };
    for (k, v) in map {
        if k.starts_with("//") || k.starts_with("__") {
            continue;
        }
        let Some(obj) = v.as_object() else {
            continue;
        };
        let roles = obj
            .get("roles")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let checkout_explicit_null = obj.get("checkout").is_some_and(Value::is_null);
        let checkout = obj
            .get("checkout")
            .and_then(Value::as_str)
            .map(str::to_string);
        out.insert(
            k.clone(),
            NodeRecord {
                raw: v.clone(),
                ssh: obj.get("ssh").and_then(Value::as_str).map(str::to_string),
                lan: obj.get("lan").and_then(Value::as_str).map(str::to_string),
                arch: obj.get("arch").and_then(Value::as_str).map(str::to_string),
                hostname: obj
                    .get("hostname")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                checkout,
                checkout_explicit_null,
                note: obj.get("note").and_then(Value::as_str).map(str::to_string),
                roles,
            },
        );
    }
    out
}

pub fn this_node(nmap: &NodeMap) -> String {
    if let Ok(env_node) = env::var("TATBOT_NODE")
        && !env_node.is_empty()
    {
        return env_node;
    }
    let host_full = gethostname::gethostname().to_string_lossy().into_owned();
    let host = host_full.split('.').next().unwrap_or(&host_full);
    for (name, rec) in nmap {
        if rec.hostname.as_deref() == Some(host) {
            return name.clone();
        }
    }
    host.to_string()
}

pub fn roles_of(nmap: &NodeMap, node: &str) -> Vec<String> {
    nmap.get(node).map(|r| r.roles.clone()).unwrap_or_default()
}

pub fn nodes_with(nmap: &NodeMap, role: &str) -> Vec<String> {
    nmap.iter()
        .filter(|(_, rec)| rec.roles.iter().any(|r| r == role))
        .map(|(n, _)| n.clone())
        .collect()
}

pub fn ssh_target<'a>(nmap: &'a NodeMap, node: &str) -> Option<&'a str> {
    nmap.get(node).and_then(|r| r.ssh.as_deref())
}

#[cfg_attr(not(tatbot_private_nouns), allow(dead_code))]
pub fn rerun_proxy(nmap: &NodeMap) -> Option<String> {
    if let Ok(forced) = env::var("TATBOT_RERUN_CONNECT")
        && !forced.is_empty()
    {
        return Some(forced);
    }
    nmap.values()
        .find(|rec| {
            rec.roles.iter().any(|r| r == "rerun-server")
                && rec.lan.as_deref().is_some_and(|s| !s.is_empty())
        })
        .and_then(|rec| rec.lan.as_deref())
        .map(|lan| format!("rerun+http://{lan}:9876/proxy"))
}

pub fn resolve_node(nmap: &NodeMap, name: &str) -> Option<String> {
    if nmap.contains_key(name) {
        return Some(name.to_string());
    }
    let matches = nodes_with(nmap, name);
    if matches.len() == 1 {
        Some(matches[0].clone())
    } else {
        None
    }
}

pub fn resolve_owner(
    nmap: &NodeMap,
    verb: &Verb,
    role: &str,
    node: &str,
    on: Option<&str>,
) -> Result<String, (String, Option<String>)> {
    let owners = nodes_with(nmap, role);
    if verb.routing == PREFER_LOCAL {
        if let Some(chosen) = on {
            if owners.iter().any(|o| o == chosen) {
                return Ok(chosen.to_string());
            }
            let fix = if owners.is_empty() {
                None
            } else {
                Some(format!(
                    "name one: tatbot --on <{}> {}",
                    owners.join("|"),
                    verb.full_name()
                ))
            };
            return Err((
                format!(
                    "{} needs role \"{role}\", which {chosen} does not hold",
                    verb.full_name()
                ),
                fix,
            ));
        }
        if owners.iter().any(|o| o == node) {
            return Ok(node.to_string());
        }
        if owners.len() == 1 {
            return Ok(owners[0].clone());
        }
        if owners.is_empty() {
            return Err((
                format!(
                    "{} needs role \"{role}\"; no node in config/nodes.json has it",
                    verb.full_name()
                ),
                None,
            ));
        }
        return Err((
            format!(
                "{} needs role \"{role}\", which {} nodes share",
                verb.full_name(),
                owners.len()
            ),
            Some(format!(
                "name one: tatbot --on <{}> {}",
                owners.join("|"),
                verb.full_name()
            )),
        ));
    }

    if owners.len() != 1 {
        let fix = if owners.is_empty() {
            format!("give exactly one node the \"{role}\" role in config/nodes.json")
        } else {
            format!("eligible: {}", owners.join(", "))
        };
        return Err((
            format!(
                "{} belongs to the single {role} owner; config/nodes.json describes {}",
                verb.full_name(),
                owners.len()
            ),
            Some(fix),
        ));
    }
    let owner = &owners[0];
    if let Some(chosen) = on
        && chosen != owner
    {
        return Err((
            format!(
                "{} belongs to role {role} on {owner}, not {chosen}",
                verb.full_name()
            ),
            Some(format!(
                "drop --on, or use: tatbot --on {owner} {}",
                verb.full_name()
            )),
        ));
    }
    Ok(owner.clone())
}

pub fn shell_quote(arg: &str) -> String {
    if arg.is_empty() {
        return "''".to_string();
    }
    let safe = arg.bytes().all(|b| {
        b.is_ascii_alphanumeric() || matches!(b, b'@' | b'%' | b'+' | b'=' | b':' | b',' | b'.' | b'/' | b'-' | b'_')
    });
    if safe {
        arg.to_string()
    } else {
        format!("'{}'", arg.replace('\'', "'\"'\"'"))
    }
}

pub fn quote_remote(arg: &str) -> String {
    if arg == "~" {
        return "~".to_string();
    }
    if let Some(rest) = arg.strip_prefix("~/") {
        return if rest.is_empty() {
            "~/".to_string()
        } else {
            format!("~/{}", shell_quote(rest))
        };
    }
    if arg.starts_with("--")
        && let Some((flag, value)) = arg.split_once('=')
    {
        if value == "~" {
            return format!("{}=\"$HOME\"", shell_quote(flag));
        }
        if let Some(rest) = value.strip_prefix("~/") {
            return format!("{}=\"$HOME\"/{}", shell_quote(flag), shell_quote(rest));
        }
    }
    shell_quote(arg)
}

pub fn home_relative(arg: &str) -> String {
    if arg.starts_with("--")
        && let Some((flag, value)) = arg.split_once('=')
    {
        return format!("{flag}={}", home_relative(value));
    }
    if let Ok(home) = env::var("HOME")
        && !home.is_empty()
        && home != "/"
    {
        if arg == home {
            return "~".to_string();
        }
        if let Some(rest) = arg.strip_prefix(&format!("{home}/")) {
            return format!("~/{rest}");
        }
    }
    arg.to_string()
}

pub fn hop_argv(
    nmap: &NodeMap,
    node: &str,
    argv: &[String],
    tty: bool,
    sync: bool,
) -> Result<Vec<String>, String> {
    let target = ssh_target(nmap, node)
        .ok_or_else(|| format!("{node} has no configured transport address"))?;
    let checkout = nmap
        .get(node)
        .and_then(|r| r.checkout.as_deref())
        .unwrap_or("~/tatbot");
    let pull = if sync {
        "git pull -q --ff-only origin main && "
    } else {
        ""
    };
    let mut env_prefix = String::new();
    if let Ok(prof) = env::var("TATBOT_PROFILE") {
        let p = prof.trim();
        if !p.is_empty() {
            env_prefix.push_str(&format!("TATBOT_PROFILE={} ", shell_quote(p)));
        }
    }
    let mut vision_vars: Vec<(String, String)> = env::vars()
        .filter(|(k, v)| k.starts_with("TATBOT_VISIOND_") && !v.is_empty())
        .collect();
    vision_vars.sort_by(|a, b| a.0.cmp(&b.0));
    for (k, v) in vision_vars {
        env_prefix.push_str(&format!("{k}={} ", shell_quote(&v)));
    }
    let quoted_args = argv
        .iter()
        .map(|a| quote_remote(a))
        .collect::<Vec<_>>()
        .join(" ");
    let remote = format!(
        "cd {} && {pull}{env_prefix}scripts/tatbot --no-hop {quoted_args}",
        quote_remote(checkout)
    );
    let mut cmd = vec![
        "ssh".to_string(),
        "-o".to_string(),
        "BatchMode=yes".to_string(),
    ];
    if tty {
        cmd.push("-t".to_string());
    }
    cmd.push(target.to_string());
    cmd.push(format!("bash -lc {}", shell_quote(&remote)));
    Ok(cmd)
}
