//! The checkout's command contract. Cargo embeds only the files shipped in
//! this tree. No script, interpreter, fleet configuration or probe is needed.
use crate::registry::{NounMeta, OWNER, Verb};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::LazyLock};

#[derive(Deserialize)]
struct Source {
    commands: Vec<Value>,
    nouns: Vec<Value>,
}

static SOURCE: LazyLock<Source> = LazyLock::new(|| {
    let mut source: Source =
        serde_json::from_str(include_str!("commands.json")).expect("command contract");
    #[cfg(tatbot_private_nouns)]
    {
        let extra: Source = serde_json::from_str(include_str!("private_commands.json"))
            .expect("private command contract");
        source.commands.extend(extra.commands);
        source.nouns.extend(extra.nouns);
    }
    source.nouns.sort_by_key(|n| n["order"].as_u64().unwrap());
    source
});

pub(crate) static NOUNS: LazyLock<Vec<NounMeta>> = LazyLock::new(|| {
    SOURCE
        .nouns
        .iter()
        .map(|row| NounMeta {
            noun: row["noun"].as_str().unwrap(),
            group: row["group"].as_str().unwrap(),
            summary: row["summary"].as_str().unwrap(),
        })
        .collect()
});

#[derive(Deserialize)]
struct Lists<'a> {
    #[serde(borrow, default)]
    wraps: Vec<&'a str>,
    #[serde(default)]
    effects: Vec<&'a str>,
    #[serde(default)]
    example: Vec<&'a str>,
    #[serde(default)]
    invariants: Vec<&'a str>,
}

pub(crate) static VERBS: LazyLock<Vec<Verb>> = LazyLock::new(|| {
    // Keep the slices used by the existing worker interfaces borrowed from
    // the same JSON, including text containing escaped characters.
    static FIELDS: LazyLock<Vec<Lists>> = LazyLock::new(|| {
        SOURCE
            .commands
            .iter()
            .map(|v| Lists::deserialize(v).expect("command lists"))
            .collect()
    });
    let mut verbs = Vec::new();
    for noun in NOUNS.iter() {
        if crate::direct::owns(noun.noun) {
            verbs.extend(crate::direct::verbs(noun.noun));
            continue;
        }
        for (row, fields) in SOURCE.commands.iter().zip(FIELDS.iter()) {
            let name = row["name"].as_str().unwrap();
            let (key, verb) = name.split_once(' ').unwrap_or((name, ""));
            if key != noun.noun {
                continue;
            }
            verbs.push(Verb {
                noun: key,
                verb,
                tier: row["tier"].as_str().unwrap(),
                group: noun.group,
                summary: row["summary"].as_str().unwrap(),
                role: row["role"].as_str(),
                wraps: &fields.wraps,
                doc: row["doc"].as_str(),
                example: &fields.example,
                needs_tool: row["needs_tool"] == true,
                passthrough: row["passthrough"].as_str(),
                tty: row["tty"] == true,
                auto_hop: row["auto_hop"] == true,
                routing: row["routing"].as_str().unwrap_or(OWNER),
                sync: row["sync"] == true,
                native: row["native"] == true,
                output: row["output"].as_str().unwrap_or("text"),
                visibility: row["visibility"].as_str().unwrap_or("private"),
                audience: row["audience"].as_str().unwrap(),
                disposition: row["disposition"].as_str().unwrap(),
                effects: &fields.effects,
                invariants: &fields.invariants,
            });
        }
    }
    verbs
});

fn argument(field: &Value) -> Value {
    let names = field["names"].as_array().unwrap();
    let first = names[0].as_str().unwrap();
    let positional = !first.starts_with('-');
    let flag = names
        .iter()
        .filter_map(Value::as_str)
        .find(|s| s.starts_with("--"))
        .unwrap_or(first);
    let dest = field["dest"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| flag.trim_start_matches('-').replace('-', "_"));
    let action = field["action"].as_str().unwrap_or("store");
    let boolean = matches!(action, "store_true" | "store_false");
    let mut spec = json!({
        "name":dest,
        "option_strings": if positional {json!([])} else {json!(names)},
        "positional":positional,
        "nargs":if boolean {json!(0)} else {field["nargs"].clone()},
        "type":field["type"].as_str().unwrap_or(if boolean {"bool"} else {"str"}),
        "default":field.get("default").cloned().unwrap_or_else(||if boolean { json!(action=="store_false") } else {Value::Null}),
        "const":if boolean {json!(action=="store_true")} else {field["const"].clone()},
        "choices":field["choices"],
        "range":null,"exclusive_bounds":null,
        "required":field["required"]==true || (positional && !matches!(field["nargs"].as_str(), Some("?" | "*"))),
        "conflict_group":field["group"],
        "action":action,
        "help":field["help"],
    });
    match field["type"].as_str() {
        Some("positive_count") => {
            spec["type"] = json!("int");
            spec["range"] = json!([1, null]);
            spec["exclusive_bounds"] = json!([false, false]);
        }
        Some("status_timeout") => {
            spec["type"] = json!("float");
            spec["range"] = json!([0.0, 300.0]);
            spec["exclusive_bounds"] = json!([true, false]);
        }
        Some("snapshot_timeout") => spec["type"] = json!("_timeout"),
        Some("nonblank") => spec["type"] = json!("str"),
        Some("int" | "float") | None => (),
        Some(other) => panic!("unknown argument type {other}"),
    }
    spec
}

pub(crate) static DECLARATIONS: LazyLock<BTreeMap<&str, Value>> = LazyLock::new(|| {
    let mut rows = BTreeMap::new();
    for raw in &SOURCE.commands {
        let name = raw["name"].as_str().unwrap();
        let mut row = raw.clone();
        let fields = raw["arguments"].as_array().into_iter().flatten();
        let dynamic = |v: &Value| {
            matches!(
                v.as_str(),
                Some("DEFAULT_HOST" | "VIEWER_HOST" | "DEPLOY_HOSTS")
            )
        };
        row["dynamic"] = json!(
            raw["example"].as_array().into_iter().flatten().any(dynamic)
                || fields.clone().any(|f| f["choices"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(dynamic))
        );
        row["fields"] = raw["arguments"].clone();
        row["arguments"] = Value::Array(fields.map(argument).collect());
        for key in ["conflict_groups", "invariants", "wraps"] {
            if row[key].is_null() {
                row[key] = json!([]);
            }
        }
        let mut example = format!("tatbot {name}");
        for word in raw["example"].as_array().into_iter().flatten() {
            example.push(' ');
            example.push_str(&crate::nodes::shell_quote(word.as_str().unwrap()));
        }
        row["example"] = json!(example);
        assert!(rows.insert(name, row).is_none(), "duplicate command {name}");
    }
    rows
});
