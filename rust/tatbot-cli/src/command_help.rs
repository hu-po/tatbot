//! Command help from the same fields the parser accepts. Preserve declared
//! order, aliases, tuple labels, choices and mutually exclusive groups.
use crate::{options, registry::Verb};
use serde_json::Value;
use std::{fmt::Write, path::Path};

fn paragraph(out: &mut String, text: &str, indent: &str) {
    let mut width = 0;
    for word in text.split_whitespace() {
        let len = word.chars().count();
        if width > 0 && width + len + 1 > 80 {
            out.push('\n');
            width = 0;
        }
        let prefix = if width == 0 { indent } else { " " };
        out.push_str(prefix);
        out.push_str(word);
        width += prefix.len() + len;
    }
    out.push('\n');
}

fn value_label(field: &Value, arg: &Value) -> String {
    if arg["type"] == "bool" {
        return String::new();
    }
    let name = arg["name"].as_str().unwrap();
    let label = match &field["metavar"] {
        Value::String(s) => s.clone(),
        Value::Array(a) => a
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(" "),
        _ => {
            if let Some(choices) = arg["choices"].as_array() {
                let choices = choices
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .unwrap_or_else(|| v.to_string())
                    })
                    .collect::<Vec<_>>();
                format!("{{{}}}", choices.join(","))
            } else if arg["positional"] == true {
                name.to_string()
            } else {
                name.to_uppercase()
            }
        }
    };
    match arg["nargs"].as_str() {
        Some("?") => format!("[{label}]"),
        Some("+") => format!("{label} ..."),
        Some("*") => format!("[{label} ...]"),
        _ => label,
    }
}

fn flag(arg: &Value) -> String {
    arg["option_strings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join(", ")
}

pub(crate) fn render(repo: &Path, verb: &Verb) -> String {
    let name = verb.full_name();
    let row = options::resolved(repo, &name);
    let args = row["arguments"].as_array().unwrap();
    let mut out = format!("usage: tatbot {name} [options]");
    for (idx, arg) in args
        .iter()
        .enumerate()
        .filter(|(_, arg)| arg["positional"] == true)
    {
        write!(out, " {}", value_label(&row["fields"][idx], arg)).unwrap();
    }
    if verb.passthrough.is_some() {
        out.push_str(" [-- ...]");
    }
    out.push_str("\n\n");
    paragraph(&mut out, &format!("[{}] {}", verb.tier, verb.summary), "");
    out.push('\n');
    for positional in [true, false] {
        if positional && !args.iter().any(|a| a["positional"] == true) {
            continue;
        }
        if positional {
            out.push_str("positional arguments:\n");
        } else {
            out.push_str("options:\n  -h, --help\n      show this help message and exit\n");
        }
        for (idx, arg) in args
            .iter()
            .enumerate()
            .filter(|(_, arg)| arg["positional"] == positional)
        {
            let label = value_label(&row["fields"][idx], arg);
            let display = format!("{} {label}", flag(arg));
            let required = if !positional && arg["required"] == true {
                " (required)"
            } else {
                ""
            };
            writeln!(out, "  {}{required}", display.trim()).unwrap();
            if let Some(help) = arg["help"].as_str().filter(|h| !h.is_empty()) {
                paragraph(&mut out, help, "      ");
            }
        }
        if positional {
            out.push('\n');
        }
    }
    for (idx, group) in row["conflict_groups"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let flags = args
            .iter()
            .filter(|arg| arg["conflict_group"] == idx)
            .map(flag)
            .collect::<Vec<_>>();
        let count = if group["required"] == true {
            "exactly"
        } else {
            "at most"
        };
        writeln!(out, "\nChoose {count} one of {}", flags.join(", ")).unwrap();
    }
    if let Some(worker) = verb.passthrough {
        writeln!(out, "\nArguments after -- pass through to {worker}.").unwrap();
    }
    if verb.noun == "check" && verb.verb.is_empty() {
        out.push_str(
            "\nResults: PASS (ran and succeeded), FAIL (ran and failed, exit 1),\n\
             SKIP (node cannot run this check; named with reason, never fatal).\n\
             Run `tatbot check -- --help` or `tatbot check --list` for full job options.\n",
        );
    }
    out
}
