//! Compiled CLI declarations for direct worker commands (`art`, `light`).
//! Argument order drives help; the `order` array drives worker argv.
use std::sync::LazyLock;

use clap::{Arg, ArgAction, Command};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::registry::{OFFLINE, OWNER, Plan, Verb};
use crate::verbs::exec_plan;
use crate::{Ctx, EXIT_USAGE};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Definition<'a> {
    noun: &'a str,
    tier: Option<&'a str>,
    verb: &'a str,
    audience: &'a str,
    summary: &'a str,
    disposition: &'a str,
    doc: &'a str,
    wraps: Vec<&'a str>,
    effects: Vec<&'a str>,
    invariants: Vec<&'a str>,
    example: Vec<&'a str>,
    arguments: Vec<Field<'a>>,
    order: Vec<&'a str>,
    #[serde(default)]
    omit_verb: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Field<'a> {
    name: &'a str,
    dest: Option<&'a str>,
    #[serde(rename = "type")]
    kind: Option<&'a str>,
    help: Option<&'a str>,
    choices: Option<Vec<&'a str>>,
    action: Option<&'a str>,
    metavar: Option<&'a str>,
    nargs: Option<&'a str>,
    #[serde(default)]
    default: Value,
    #[serde(default)]
    required: bool,
    #[serde(default)]
    joined: bool,
    #[serde(default)]
    omit_empty: bool,
}

// Borrow strings from a single decoded copy, including escaped text. The Rust
// registry references these slices for the lifetime of the process.
static DEFINITIONS: LazyLock<Vec<Definition>> = LazyLock::new(|| {
    static SOURCE: LazyLock<Value> = LazyLock::new(|| {
        let mut lights: Vec<Value> = serde_json::from_str(include_str!(
            "light.json"
        ))
        .expect("light command declarations");
        for row in &mut lights {
            row["noun"] = json!("light");
        }
        #[allow(unused_mut)]
        let mut rows: Vec<Value> = serde_json::from_str(include_str!(
            "art.json"
        ))
        .expect("art command declarations");
        #[cfg(tatbot_private_nouns)]
        rows.extend(
            serde_json::from_str::<Vec<Value>>(include_str!(
                "art_extra.json"
            ))
            .expect("additional art command declarations"),
        );
        for row in &mut rows {
            row["noun"] = json!("art");
        }
        lights.extend(rows);
        Value::Array(lights)
    });
    Vec::deserialize(&*SOURCE).expect("invalid worker command declaration")
});

pub fn owns(noun: &str) -> bool {
    matches!(noun, "art" | "light")
}

pub fn verbs(noun: &'static str) -> impl Iterator<Item = Verb> {
    DEFINITIONS
        .iter()
        .filter(move |d| d.noun == noun)
        .map(move |d| Verb {
            noun,
            verb: d.verb,
            tier: d.tier.unwrap_or(OFFLINE),
            group: if noun == "light" {
                "operator"
            } else {
                "development"
            },
            summary: d.summary,
            role: None,
            wraps: &d.wraps,
            doc: Some(d.doc),
            example: &d.example,
            needs_tool: false,
            passthrough: None,
            tty: false,
            auto_hop: false,
            routing: OWNER,
            sync: false,
            native: false,
            output: if noun == "light" { "json" } else { "text" },
            visibility: if noun == "light" { "private" } else { "public" },
            audience: d.audience,
            disposition: d.disposition,
            effects: &d.effects,
            invariants: &d.invariants,
        })
}

fn declaration(noun: &str, name: &str) -> &'static Definition<'static> {
    DEFINITIONS
        .iter()
        .find(|d| d.noun == noun && d.verb == name)
        .expect("registered worker verb")
}

impl Field<'static> {
    fn id(&self) -> &'static str {
        self.name.trim_start_matches("--")
    }

    fn positional(&self) -> bool {
        !self.name.starts_with("--")
    }

    fn required(&self) -> bool {
        self.required || self.positional() && !matches!(self.nargs, Some("*" | "?"))
    }

    fn option(&'static self) -> Arg {
        let mut arg = Arg::new(self.id()).required(self.required());
        if !self.positional() {
            arg = arg.long(self.id());
        }
        if let Some(help) = self.help {
            arg = arg.help(help);
        }
        if let Some(metavar) = self.metavar {
            arg = arg.value_name(metavar);
        }
        if let Some(default) = self.default.as_str() {
            arg = arg.default_value(default);
        }
        if let Some(choices) = &self.choices {
            arg = arg.value_parser(clap::builder::PossibleValuesParser::new(
                choices.iter().copied(),
            ));
        }
        if let Some(kind) = self.kind {
            arg = arg.value_parser(move |value: &str| match kind {
                "int" => value
                    .parse::<i64>()
                    .map(|n| n.to_string())
                    .map_err(|e| e.to_string()),
                "float" => value
                    .parse::<f64>()
                    .map(|n| format!("{n:?}"))
                    .map_err(|e| e.to_string()),
                _ => Err(format!("unknown argument type {kind}")),
            });
        }
        match self.action {
            Some("store_true") => arg.action(ArgAction::SetTrue),
            Some("append") => arg.action(ArgAction::Append),
            _ => match self.nargs {
                Some("*") => arg.num_args(0..),
                Some("+") => arg.num_args(1..),
                _ => arg,
            },
        }
    }

    fn schema(&self) -> Value {
        let flag = self.action == Some("store_true");
        json!({
            "name": self.dest.map(String::from).unwrap_or_else(|| self.id().replace('-', "_")), "positional": self.positional(),
            "option_strings": if self.positional() {json!([])} else {json!([self.name])},
            "type": if flag {"bool"} else {self.kind.unwrap_or("str")}, "choices": self.choices, "help": self.help,
            "required": self.required(), "action": self.action.unwrap_or("store"),
            "nargs": if flag {json!(0)} else {json!(self.nargs)},
            "default": if flag {json!(false)} else {self.default.clone()},
            "const": flag.then_some(true), "range": null, "exclusive_bounds": null, "conflict_group": null,
        })
    }

    fn forward(&self, matches: &clap::ArgMatches, argv: &mut Vec<String>) {
        if self.action == Some("store_true") {
            if matches.get_flag(self.id()) {
                argv.push(self.name.into());
            }
            return;
        }
        for value in matches.get_many::<String>(self.id()).into_iter().flatten() {
            if self.omit_empty && value.is_empty() {
                continue;
            }
            if self.positional() {
                argv.push(value.clone());
            } else if self.joined {
                argv.push(format!("{}={value}", self.name));
            } else {
                argv.extend([self.name.into(), value.clone()]);
            }
        }
    }
}

pub fn command(verb: &Verb) -> Command {
    Command::new(verb.verb)
        .bin_name(format!("tatbot {}", verb.full_name()))
        .about(verb.summary)
        .args_override_self(true)
        .allow_negative_numbers(true)
        .args(
            declaration(verb.noun, verb.verb)
                .arguments
                .iter()
                .map(Field::option),
        )
}

pub fn add_schema(row: &mut Value) {
    let d = declaration(row["noun"].as_str().unwrap(), row["verb"].as_str().unwrap());
    row["arguments"] = Value::Array(d.arguments.iter().map(Field::schema).collect());
    row["conflict_groups"] = json!([]);
}

pub fn plan(ctx: &Ctx, verb: &Verb, args: &[String]) -> Result<Plan, (i32, String)> {
    let matches = command(verb)
        .try_get_matches_from(std::iter::once(verb.verb).chain(args.iter().map(String::as_str)))
        .map_err(|e| (EXIT_USAGE, e.to_string()))?;
    let d = declaration(verb.noun, verb.verb);
    let mut argv = Vec::new();
    if d.noun == "light" {
        argv.push("python3".into());
    }
    argv.push(ctx.repo_path(verb.wraps[0]));
    if d.noun == "light" && ctx.json {
        argv.push("--json".into());
    }
    if !d.omit_verb {
        argv.push(verb.verb.into());
    }
    for name in &d.order {
        let field = d
            .arguments
            .iter()
            .find(|f| f.id() == *name)
            .expect("declared argument");
        field.forward(&matches, &mut argv);
    }
    exec_plan(argv, &[], &[])
}
