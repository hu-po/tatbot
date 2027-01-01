//! Read the ROS owner's configuration, which can differ from the local seed.
use super::{Failure, Result, Runner, Target, transport::tail};
use crate::{EXIT_HW_UNREACHABLE, EXIT_USAGE, gates, nodes, shell_join, workspace};
use serde_json::Value;
use std::{fs, path::Path};

pub(super) fn bad(e: impl std::fmt::Display) -> Failure {
    (1, e.to_string())
}

pub(super) fn report(r: &mut Runner, t: &Target, name: &str, args: &[String]) -> Result<Value> {
    let cmd = format!(
        r#"PYTHONPATH="$TATBOT_REPO/scripts/lib:$PYTHONPATH" python3 -m tatbot_cli.ros_{name} {}"#,
        shell_join(args)
    );
    let argv = t.shell(&t.in_env(&cmd), false);
    if !r.ctx.dry_run
        && r.ctx.json
        && name == "cartridge"
        && args.first().is_some_and(|a| a == "observe")
    {
        let _ = writeln!(r.err, "[{name}] {}", shell_join(&argv));
    } else {
        r.announce(name, &argv);
    }
    if r.ctx.dry_run {
        return Ok(Value::Null);
    }
    let p = r.capture(&argv, None)?;
    if p.status.code() == Some(255) {
        return Err((
            EXIT_HW_UNREACHABLE,
            format!("no answer from {}: {}", t.node, tail(&p.stderr)),
        ));
    }
    let text = String::from_utf8_lossy(&p.stdout);
    let doc: Value =
        serde_json::from_str(text.trim().lines().next_back().unwrap_or("")).map_err(|_| {
            bad(format!(
                "no report from {}: {}",
                t.node,
                tail(if p.stderr.is_empty() {
                    &p.stdout
                } else {
                    &p.stderr
                })
            ))
        })?;
    if doc["ok"] != true {
        return Err((
            doc["code"].as_i64().filter(|v| *v > 0).unwrap_or(1) as i32,
            doc["message"].as_str().unwrap_or("refused").into(),
        ));
    }
    Ok(doc)
}

pub(super) fn yaml(path: &Path) -> Result<Value> {
    let text = fs::read(path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
    serde_yaml::from_slice(&text).map_err(|e| bad(format!("{}: {e}", path.display())))
}

fn local_palette(repo: &Path, palettes: &Value) -> Result<String> {
    if let Some(doc) = workspace::record(repo, "palette.json").map_err(bad)? {
        if doc["schema"] != "tatbot.palette-fit/1" || !doc["revision"].is_string() {
            return Err(bad("not a tatbot.palette-fit/1 record"));
        }
        return Ok(doc["revision"].as_str().unwrap().into());
    }
    let id = gates::configured_tool(repo)
        .map_err(bad)?
        .filter(|id| gates::known_tools(repo).contains(id))
        .ok_or_else(|| bad("no known fitted tool"))?;
    let tool = yaml(&repo.join(format!("config/tools/{id}.yaml")))?;
    let kind = tool["kind"]
        .as_str()
        .ok_or_else(|| bad("missing tool kind"))?;
    serving(palettes, &id, kind)
}

pub(super) fn serving(palettes: &Value, id: &str, kind: &str) -> Result<String> {
    let found: Vec<_> = palettes
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(_, row)| {
            row["serves"]
                .as_array()
                .is_some_and(|kinds| kinds.iter().any(|k| k == kind))
        })
        .map(|(name, _)| name.clone())
        .collect();
    match found.as_slice() {
        [one] => Ok(one.clone()),
        [] => Err(bad(format!(
            "no palette in config/palette_geometry.json serves {id}'s kind '{kind}': name it in one's `serves`, or fit one with `tatbot ros palette fit`"
        ))),
        _ => Err(bad(format!(
            "config/palette_geometry.json: {} all serve '{kind}'; one palette serves a kind",
            found.join(", ")
        ))),
    }
}

pub(super) struct Palette {
    pub revision: String,
    pub relay: Value,
}

pub(super) fn fitted(r: &mut Runner, t: &Target) -> Result<Palette> {
    let selected = super::palette::fitted(r, t)?;
    let repo = &r.ctx.repo;
    let reg: Value =
        serde_json::from_slice(&fs::read(repo.join("config/palette_geometry.json")).map_err(bad)?)
            .map_err(bad)?;
    let palettes = &reg["palettes"];
    let revision = match selected {
        Some(rev) => rev,
        None => local_palette(repo, palettes)?,
    };
    spec(palettes, revision)
}

pub(super) fn carrying(repo: &Path, part: &str) -> Result<Palette> {
    let reg: Value =
        serde_json::from_slice(&fs::read(repo.join("config/palette_geometry.json")).map_err(bad)?)
            .map_err(bad)?;
    let palettes = &reg["palettes"];
    let obj = palettes
        .as_object()
        .ok_or_else(|| bad("config/palette_geometry.json: missing palettes"))?;
    let mut found = Vec::new();
    for rev in obj.keys() {
        let pal = spec(palettes, rev.clone())?;
        let carries = match &pal.relay[part] {
            Value::Bool(b) => *b,
            Value::String(s) => !s.is_empty(),
            _ => false,
        };
        if carries {
            found.push(pal);
        }
    }
    if found.len() != 1 {
        return Err(bad(format!(
            "config/palette_geometry.json: {} palettes carry a {part}; the verbs for it expect one",
            found.len()
        )));
    }
    Ok(found.pop().unwrap())
}

pub(super) fn spec(palettes: &Value, revision: String) -> Result<Palette> {
    let relay = &palettes[&revision]["relay"];
    if !relay["role"].is_string() {
        return Err(bad(format!(
            "config/palette_geometry.json describes no relay for palette '{revision}'"
        )));
    }
    for field in ["estop", "probe", "machine"] {
        if field == "machine" && relay[field].is_null() {
            continue;
        }
        if !relay[field]
            .as_str()
            .is_some_and(|v| !v.is_empty() && v.chars().all(|c| c.is_alphanumeric() || c == '_'))
        {
            return Err(bad(format!(
                "config/palette_geometry.json {revision}: relay.{field} is a GPIO line name or 'usb'"
            )));
        }
    }
    if !matches!(relay["probe_touched"].as_str(), Some("high" | "low")) {
        return Err(bad(format!(
            "config/palette_geometry.json {revision}: relay.probe_touched is high or low"
        )));
    }
    Ok(Palette {
        revision,
        relay: relay.clone(),
    })
}

pub(super) fn role_lan(map: &nodes::NodeMap, role: &str) -> Option<String> {
    let owners = nodes::nodes_with(map, role);
    if let [one] = owners.as_slice() {
        return map[one].lan.clone().filter(|addr| !addr.is_empty());
    }
    None
}

impl Palette {
    pub fn relay_addr(&self, map: &nodes::NodeMap, ns: &Value, what: &str) -> Result<String> {
        let role = self.relay["role"].as_str().unwrap();
        ns["relay_addr"].as_str().filter(|v|!v.is_empty()).map(String::from).or_else(||role_lan(map,role)).ok_or_else(||(EXIT_USAGE,format!("{what} needs the relay's address: pass --relay-addr ADDR, or record the {role} node's `lan` in config/nodes.json ({}'s relay)",self.revision)))
    }
}
