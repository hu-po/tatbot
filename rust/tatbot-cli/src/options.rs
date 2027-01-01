//! Compiled argument specifications. Resolve and validate before routing, even
//! when no worker or Python environment exists on this machine.
use crate::{EXIT_USAGE, registry::Verb};
use serde_json::{Value, json};
pub fn declaration(name: &str) -> &'static Value {
    crate::catalog::DECLARATIONS.get(name).unwrap_or(&Value::Null)
}

fn convert(field: &Value, s: &str) -> Result<Value, String> {
    let bad = || format!("invalid {} for {}: {s:?}", field["type"], field["name"]);
    let v = match field["type"].as_str() {
        Some("int") => json!(s.parse::<i64>().map_err(|_| bad())?),
        Some("float" | "_timeout") => {
            let n = s.parse::<f64>().map_err(|_| bad())?;
            if !n.is_finite() {
                return Err(bad());
            }
            json!(if field["type"] == "_timeout" {
                n.clamp(0.5, 15.0)
            } else {
                n
            })
        }
        _ => json!(s),
    };
    if let Some(choices) = field["choices"].as_array()
        && !choices.contains(&v)
    {
        return Err(format!(
            "invalid choice {s:?} for {} (choose from {})",
            field["name"], field["choices"]
        ));
    }
    if let Some(n) = v.as_f64() {
        for i in [0usize, 1] {
            if let Some(b) = field["range"][i].as_f64()
                && (if i == 0 { n < b } else { n > b }
                    || (n == b && field["exclusive_bounds"][i] == true))
            {
                return Err(bad());
            }
        }
    }
    Ok(v)
}

fn operand(s: &str) -> bool {
    !s.starts_with('-') || s == "-" || s.parse::<f64>().is_ok()
}

fn arity(field: &Value) -> (usize, usize) {
    match field["nargs"].as_str() {
        Some("*") => (0, usize::MAX),
        Some("?") => (0, 1),
        Some("+") => (1, usize::MAX),
        _ => {
            let n = field["nargs"].as_u64().unwrap_or(1) as usize;
            (n, n)
        }
    }
}

fn assign(ns: &mut Value, field: &Value, operands: &[&str]) -> Result<(), String> {
    let name = field["name"].as_str().unwrap();
    let (min, max) = arity(field);
    if operands.len() < min || operands.len() > max {
        return Err(format!("wrong number of arguments for {name}"));
    }
    let values = operands
        .iter()
        .map(|v| convert(field, v))
        .collect::<Result<Vec<_>, _>>()?;
    let value = if max > 1 {
        Value::Array(values)
    } else {
        values
            .into_iter()
            .next()
            .unwrap_or_else(|| field["const"].clone())
    };
    if field["action"] == "append" {
        if ns[name].is_null() {
            ns[name] = json!([]);
        }
        ns[name].as_array_mut().unwrap().push(value);
    } else {
        ns[name] = value;
    }
    Ok(())
}

fn decode(row: &Value, args: &[String]) -> Result<Value, String> {
    let fields = row["arguments"]
        .as_array()
        .ok_or("missing argument declaration")?;
    let mut ns = json!({});
    let mut seen = std::collections::HashSet::new();
    let mut positionals = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let token = args[i].as_str();
        i += 1;
        if operand(token) {
            positionals.push(token);
            continue;
        }
        let (key, attached) = token
            .split_once('=')
            .map_or((token, None), |(k, v)| (k, Some(v)));
        let f = fields
            .iter()
            .find(|f| {
                f["option_strings"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|o| o == key)
            })
            .ok_or_else(|| format!("unrecognized argument {key}"))?;
        let mut words = Vec::new();
        if let Some(word) = attached {
            words.push(word);
        } else {
            let (_, max) = arity(f);
            while words.len() < max && i < args.len() && (operand(&args[i]) || (arity(f).0 == max && matches!(args[i].as_str(), "-q" | "-v"))) {
                words.push(args[i].as_str());
                i += 1;
            }
        }
        assign(&mut ns, f, &words)?;
        seen.insert(f["name"].as_str().unwrap());
    }
    let mut pos = positionals.as_slice();
    for (idx, f) in fields.iter().enumerate() {
        let name = f["name"].as_str().unwrap();
        if f["positional"] == true {
            let remaining: usize = fields[idx + 1..]
                .iter()
                .filter(|v| v["positional"] == true)
                .map(|v| arity(v).0)
                .sum();
            let (min, max) = arity(f);
            let take = pos.len().saturating_sub(remaining).min(max);
            if take < min {
                return Err(format!("missing required argument {name}"));
            }
            if take > 0 || max > 1 && f["default"].is_null() {
                assign(&mut ns, f, &pos[..take])?;
                pos = &pos[take..];
                seen.insert(name);
            }
        } else if f["required"] == true && !seen.contains(name) {
            return Err(format!(
                "missing required argument {}",
                f["option_strings"][0]
            ));
        }
        if !seen.contains(name) {
            ns[name] = f["default"].clone();
        }
    }
    if let Some(extra) = pos.first() {
        return Err(format!("unexpected argument {extra}"));
    }
    for (idx, g) in row["conflict_groups"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let members = fields
            .iter()
            .filter(|f| f["conflict_group"] == idx)
            .map(|f| f["name"].as_str().unwrap())
            .collect::<Vec<_>>();
        let n = members.iter().filter(|s| seen.contains(**s)).count();
        if n > 1 || (n == 0 && g["required"] == true) {
            return Err(format!("choose one of {}", members.join(", ")));
        }
    }
    Ok(ns)
}

pub(crate) struct Targets {
    pub(crate) order: Vec<String>,
    first: String,
    viewer: String,
    deploy: Vec<String>,
}

impl Targets {
    pub(crate) fn new(repo: &std::path::Path, nmap: &crate::nodes::NodeMap) -> Self {
        let src = std::fs::read_to_string(repo.join("config/nodes.json")).unwrap_or_default();
        let mut nodes = nmap.iter().collect::<Vec<_>>();
        nodes.sort_by_key(|(name, _)| src.find(&format!("\"{name}\"")).unwrap_or(usize::MAX));
        let first = nodes
            .iter()
            .find(|(_, n)| !n.roles.is_empty())
            .map(|(name, _)| (*name).clone())
            .unwrap_or_else(|| "<node>".into());
        let mut viewer = first.clone();
        let mut deploy = Vec::new();
        for role in ["rerun-server", "overhead-depth"] {
            let names = nodes
                .iter()
                .filter(|(_, n)| n.roles.iter().any(|r| r == role))
                .map(|(name, _)| (*name).clone())
                .collect::<Vec<_>>();
            if role == "rerun-server"
                && let Some(name) = names.first()
            {
                viewer = name.clone();
            }
            if names.len() == 1 && !deploy.contains(&names[0]) {
                deploy.push(names[0].clone());
            }
        }
        Self {
            order: nodes.into_iter().map(|(name, _)| name.clone()).collect(),
            first,
            viewer,
            deploy,
        }
    }
    pub(crate) fn owners(&self, nmap: &crate::nodes::NodeMap, role: &str) -> Vec<String> {
        self.order.iter().filter(|name| nmap[*name].roles.iter().any(|r| r == role)).cloned().collect()
    }

    // Shared by both schema versions and --explain. Only the Rust registry
    // owns the checks the binary actually runs, including tool resolution.
    pub(crate) fn reference(&self, verb: &Verb) -> Value {
        if crate::direct::owns(verb.noun) {
            json!({
                "invariants": verb.invariants,
                "summary": verb.summary,
                "disposition": verb.disposition,
                "doc": verb.doc,
                "example": verb.example_command(),
                "wraps": verb.wraps,
            })
        } else {
            self.row(&verb.full_name())
        }
    }

    fn row(&self, name: &str) -> Value {
        let mut row = declaration(name).clone();
        if row["dynamic"] != true {
            return row;
        }
        for field in row["arguments"].as_array_mut().unwrap() {
            if let Some(choices) = field["choices"].as_array_mut() {
                let mut resolved = Vec::new();
                for value in choices.drain(..) {
                    match value.as_str() {
                        Some("DEPLOY_HOSTS") => resolved.extend(self.deploy.iter().map(|node| json!(node))),
                        Some("VIEWER_HOST") => resolved.push(json!(self.viewer)),
                        _ => resolved.push(value),
                    }
                }
                *choices = resolved;
            }
        }
        if let Some(example) = row["example"].as_str() {
            row["example"] = json!(example
                .replace("DEFAULT_HOST", &crate::nodes::shell_quote(&self.first))
                .replace("VIEWER_HOST", &crate::nodes::shell_quote(&self.viewer)));
        }
        row
    }
}

pub fn resolved(repo: &std::path::Path, name: &str) -> std::borrow::Cow<'static, Value> {
    if declaration(name)["dynamic"] == true {
        std::borrow::Cow::Owned(Targets::new(repo, &crate::nodes::load_nodes(repo)).row(name))
    } else {
        std::borrow::Cow::Borrowed(declaration(name))
    }
}

pub(crate) fn parse(verb: &Verb, args: &[String]) -> Result<Value, (i32, String)> {
    parse_at(&crate::repo_root(), verb, args)
}
pub(crate) fn parse_at(
    repo: &std::path::Path,
    verb: &Verb,
    args: &[String],
) -> Result<Value, (i32, String)> {
    decode(&resolved(repo, &verb.full_name()), args)
        .map_err(|s| (EXIT_USAGE, format!("tatbot {}: {s}", verb.full_name())))
}

pub(crate) use crate::reference::render;
