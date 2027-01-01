//! Render from the live command schema. Public examples and role owners depend
//! on the selected checkout, even when a binary was built on a different host.
use std::collections::BTreeSet;
use std::fmt::Write;
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde::Deserialize;

use crate::{EXIT_NAMES_TABLE, nodes::NodeMap, options::Targets, registry, shell_join};

#[derive(Deserialize)]
struct Schema {
    nouns: Vec<Noun>,
    verbs: Vec<Command>,
}

#[derive(Deserialize)]
struct Noun {
    noun: String,
    summary: String,
}

#[derive(Deserialize)]
struct Command {
    name: String,
    noun: String,
    tier: String,
    summary: String,
    audience: String,
    visibility: String,
    disposition: String,
    nodes: Option<Vec<String>>,
    role: Option<String>,
    role_from: Option<String>,
    requirements: Requirements,
    effects: Vec<String>,
    wraps: Vec<String>,
    needs_tool: bool,
    passthrough: Option<String>,
    example: String,
}

#[derive(Deserialize)]
struct Requirements {
    auto_hop: bool,
}

impl Command {
    fn owner(&self) -> String {
        if self.wraps.is_empty() {
            return "native".into();
        }
        self.wraps
            .iter()
            .map(|w| format!("`{w}`"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    fn placement(&self) -> String {
        if let Some(role) = &self.role {
            let routed = if self.requirements.auto_hop {
                ", routed"
            } else {
                ""
            };
            format!("role `{role}`{routed}")
        } else {
            self.role_from.as_deref().unwrap_or("any node").into()
        }
    }

    fn row(&self, public: Option<&Public>) -> String {
        let location = if public.is_some() {
            "this checkout".into()
        } else if let Some(nodes) = self.nodes.as_ref().filter(|nodes| !nodes.is_empty()) {
            nodes.join(", ")
        } else {
            self.role_from.as_deref().unwrap_or("any").into()
        };
        let mut extras = Vec::new();
        if self.needs_tool {
            extras.push("`--ee-tool`".to_owned());
        }
        if let Some(backend) = &self.passthrough {
            extras.push(format!("`--` → {backend}"));
        }
        let mut summary = self.summary.clone();
        if !extras.is_empty() {
            write!(summary, " ({})", extras.join("; ")).unwrap();
        }
        if let Some(scrub) = public {
            summary = scrub.text(&summary);
        }
        format!(
            "| `{}` | `{}` | {location} | {} | {} |",
            self.name,
            self.tier,
            self.owner(),
            summary.replace('|', "\\|")
        )
    }
}

const AUDIENCES: &[&str] = &[
    "primary",
    "advanced",
    "compatibility",
    "internal",
    "experimental",
];

fn audit(verbs: &[Command]) -> String {
    let mut out = AUDIT_INTRO.replace("{count}", &verbs.len().to_string());
    for audience in AUDIENCES {
        let rows: Vec<_> = verbs.iter().filter(|v| v.audience == *audience).collect();
        if rows.is_empty() {
            continue;
        }
        writeln!(out, "\n## {audience} ({})\n", rows.len()).unwrap();
        writeln!(out, "| command | tier | runs on | implemented by | effects | why here |\n| --- | --- | --- | --- | --- | --- |").unwrap();
        for v in rows {
            writeln!(
                out,
                "| `tatbot {}` | `{}` | {} | {} | {} | {} |",
                v.name,
                v.tier,
                v.placement(),
                v.owner(),
                v.effects.join(", "),
                v.disposition
            )
            .unwrap();
        }
    }
    out
}

struct Public<'a> {
    repo: &'a Path,
    nodes: Option<Regex>,
}

impl<'a> Public<'a> {
    fn new(repo: &'a Path, nmap: &NodeMap) -> Self {
        let mut names: Vec<_> = nmap.keys().filter(|n| !n.is_empty()).collect();
        names.sort_by_key(|n| std::cmp::Reverse(n.len()));
        let nodes = (!names.is_empty()).then(|| {
            let alt = names
                .iter()
                .map(|n| regex::escape(n))
                .collect::<Vec<_>>()
                .join("|");
            Regex::new(&format!("(?i)(?:^|[^a-z0-9])({alt})(?:$|[^a-z0-9])"))
                .expect("escaped node names")
        });
        Self { repo, nodes }
    }

    fn text(&self, value: &str) -> String {
        static PATH: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"(^|[^\w/])(?:~/|/)[^ )`]+").unwrap());
        static TAG: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"--tag(?:=|\s+)[^ )`]+").unwrap());
        static VISION: LazyLock<Regex> =
            LazyLock::new(|| Regex::new("(?i)cameras, calibration, tracking, deploy").unwrap());
        let mut text = String::new();
        let mut start = 0;
        if let Some(nodes) = &self.nodes {
            // Leave the trailing delimiter for the next name, e.g. "a,b".
            while let Some(caps) = nodes.captures_at(value, start) {
                let name = caps.get(1).unwrap();
                text.push_str(&value[start..name.start()]);
                text.push_str("configured host");
                start = name.end();
            }
        }
        text.push_str(&value[start..]);
        let text = PATH.replace_all(&text, "${1}<path>");
        let text = TAG.replace_all(&text, "--tag <label>");
        VISION
            .replace_all(&text, "offline vision processing and calibration")
            .into_owned()
    }

    fn argument(&self, arg: &str) -> String {
        static RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d{8}T\d{6}Z-").unwrap());
        let node = self.nodes.as_ref().and_then(|nodes| nodes.captures(arg));
        if node.as_ref().is_some_and(|m| &m[1] == arg) {
            "<configured-node>".into()
        } else if (arg.contains("tool") && !arg.starts_with('-'))
            || self
                .repo
                .join("config/tools")
                .join(format!("{arg}.yaml"))
                .is_file()
        {
            "<tool-id>".into()
        } else if arg.starts_with("inkcap_") || arg.starts_with("nighthawk_") {
            "<inventory-id>".into()
        } else if arg.starts_with("~/") || arg.starts_with(['/', '<']) {
            "<path>".into()
        } else if RUN.is_match(arg) || arg.contains("run-id") || node.is_some() {
            "<run-id>".into()
        } else {
            self.text(arg)
        }
    }

    fn example(&self, v: &Command) -> String {
        let tokens = shlex::split(&v.example).expect("shell-quoted command example");
        let args: Vec<_> = tokens
            .iter()
            .skip(1 + v.name.split_whitespace().count())
            .map(|s| self.argument(s))
            .collect();
        format!("tatbot {} {}", v.name, shell_join(&args))
            .trim_end()
            .into()
    }
}

fn tiers(out: &mut String, shown: &[&Command], full: bool) {
    writeln!(out, "\n## Safety tiers\n").unwrap();
    if full {
        writeln!(out, "| tier | meaning | gates |\n| --- | --- | --- |").unwrap();
        for &tier in registry::TIERS {
            let gates = registry::tier_gates(tier).join("; ");
            writeln!(
                out,
                "| `{tier}` | {} | {} |",
                registry::tier_meaning(tier),
                if gates.is_empty() { "—" } else { &gates }
            )
            .unwrap();
        }
    } else {
        writeln!(out, "Use `--explain` on a command to see its declared gates.\n\n| tier | meaning |\n| --- | --- |").unwrap();
        let mut seen = BTreeSet::new();
        for v in shown {
            if seen.insert(&v.tier) {
                writeln!(
                    out,
                    "| `{}` | {} |",
                    v.tier,
                    registry::tier_meaning(&v.tier)
                )
                .unwrap();
            }
        }
    }
}

pub(crate) fn render(repo: &Path, nmap: &NodeMap, full: bool, disposition: bool) -> String {
    let raw = registry::schema_json(repo, nmap, 2).expect("supported CLI schema version");
    let schema: Schema = serde_json::from_value(raw).expect("CLI schema v2 reference fields");
    if disposition {
        return audit(&schema.verbs);
    }
    let public = (!full).then(|| Public::new(repo, nmap));
    let shown: Vec<_> = schema
        .verbs
        .iter()
        .filter(|v| full || v.visibility == "public")
        .collect();
    let mut out = String::from(if full { FULL_HEADER } else { PUBLIC_HEADER });
    out.push_str(&USAGE.replace(
        "{routing}",
        if full {
            "`--on <node>`, `--ee-tool <id>`, "
        } else {
            ""
        },
    ));
    writeln!(out, "## Exit codes\n\n| code | meaning |\n| --- | --- |").unwrap();
    for (code, name) in EXIT_NAMES_TABLE {
        writeln!(out, "| {code} | {name} |").unwrap();
    }
    tiers(&mut out, &shown, full);
    if full && !nmap.is_empty() {
        writeln!(out, "\n## Nodes and roles\n\nFrom `config/nodes.json` (targets are the canonical Tailscale addresses).\n\n| node | ssh | arch | roles |\n| --- | --- | --- | --- |").unwrap();
        for name in Targets::new(repo, nmap).order {
            let rec = &nmap[&name];
            writeln!(
                out,
                "| `{name}` | `{}` | {} | {} |",
                rec.ssh.as_deref().unwrap_or_default(),
                rec.arch.as_deref().unwrap_or_default(),
                rec.roles.join(", ")
            )
            .unwrap();
        }
    }
    writeln!(out, "\n## Verbs\n").unwrap();
    let mut current = "";
    for v in &shown {
        if current != v.noun {
            current = &v.noun;
            let summary = &schema
                .nouns
                .iter()
                .find(|n| n.noun == current)
                .expect("registered noun")
                .summary;
            let summary = public
                .as_ref()
                .map_or_else(|| summary.clone(), |s| s.text(summary));
            let suffix = if summary.is_empty() {
                String::new()
            } else {
                format!(" — {summary}")
            };
            writeln!(out, "\n### `tatbot {current}`{suffix}\n\n| verb | tier | runs on | wraps | summary |\n| --- | --- | --- | --- | --- |").unwrap();
        }
        writeln!(out, "{}", v.row(public.as_ref())).unwrap();
    }
    out.push_str(COMPLETION);
    for v in shown {
        if let Some(scrub) = &public {
            writeln!(out, "{}", scrub.example(v)).unwrap();
        } else {
            writeln!(out, "{}", v.example).unwrap();
        }
    }
    out.push_str("```\n");
    out
}

const PUBLIC_HEADER: &str = r#"# `tatbot` command reference

<!-- GENERATED by `scripts/tatbot schema --md > docs/cli.md`. Do not edit; `scripts/check cli` fails when stale. -->

Public CLI workflows. The tier beside each command indicates whether it can move the arm. The complete machine-readable reference is available with `tatbot schema --json`.

"#;

const FULL_HEADER: &str = r#"# `tatbot` command reference (complete)

<!-- GENERATED by `scripts/tatbot schema --md --full`. Do not edit; `scripts/check cli` fails when stale. The public subset is docs/cli.md. -->

Every verb, tier, node and example. Current [interface contract](cli-contract.md).

"#;

const USAGE: &str = r#"```
tatbot [global flags] <noun> [verb] [args] [-- passthrough args]
```

The global options `--json`, `--dry-run`, {routing}and `--explain` may appear anywhere before the first `--`. Command options take precedence. A global option taking a value accepts `--flag value` or `--flag=value`. Giving it two different values is a usage error. Short `-q` and `-v` are also global anywhere before `--` unless a command owns them or takes a backend remainder, where they go to the backend (place them before the noun to use them globally there).

`--json` execution is supported only by commands declaring structured output in `schema --json`; all commands support JSON plans and explanations. Backend flags on structured commands require `--`; tokens after it are preserved.

CLI-owned exit codes are below. Executed backends and SSH retain their own exit codes and error output; backend failures are not remapped to 1.

"#;

const COMPLETION: &str = r#"
## Bash completion

Generate and source completion explicitly (Bash 4+):

```sh
tatbot completion bash > /tmp/tatbot-completion.bash
source /tmp/tatbot-completion.bash
```

Generation prints shell code; it does not install anything or edit shell startup files. Completion is generated from the canonical commands, options and choices.


## Examples

```
"#;

const AUDIT_INTRO: &str = r#"# `tatbot` command disposition

<!-- GENERATED by `scripts/tatbot schema --disposition`. Do not edit; `scripts/check cli` fails when stale. -->

Every one of the {count} commands this checkout provides, and who it is for. Ordinary `--help` shows the **primary** ones; `--help-all` shows all of them, and `tatbot schema --json` always has every one. To remove a command, delete it with its callers; a command a release announced also needs a release note.

See the [interface contract](cli-contract.md) for the grammar and `tatbot schema --md --full` for arguments and examples.

"#;

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::nodes::load_nodes;

    #[test]
    fn redact_only_complete_names_and_private_example_args() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path();
        fs::create_dir_all(repo.join("config/tools")).unwrap();
        fs::write(repo.join("config/tools/sample.yaml"), "").unwrap();
        fs::write(
            repo.join("config/nodes.json"),
            r#"{"relay": {}, "relay-a": {}, "lab.1": {}}"#,
        )
        .unwrap();
        let scrub = Public::new(repo, &load_nodes(repo));
        assert_eq!(
            scrub.text("ReLaY-A,lab.1 relay2 xrelay labX1"),
            "configured host,configured host relay2 xrelay labX1"
        );
        assert_eq!(
            scrub.text("open /tmp/input with --tag=mine or ~/out"),
            "open <path> with --tag <label> or <path>"
        );
        assert_eq!(scrub.argument("lab.1"), "<configured-node>");
        assert_eq!(scrub.argument("prefix-relay-suffix"), "<run-id>");
        assert_eq!(scrub.argument("sample"), "<tool-id>");
        assert_eq!(scrub.argument("--ee-tool"), "--ee-tool");
        assert_eq!(scrub.argument("inkcap_example"), "<inventory-id>");
        assert_eq!(scrub.argument("~/example"), "<path>");
        assert_eq!(scrub.argument("two words"), "two words");
    }

    #[test]
    fn selected_checkout_controls_command_availability_and_node_order() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path();
        fs::create_dir_all(repo.join("config")).unwrap();
        let empty = render(repo, &NodeMap::new(), true, false);
        assert!(!empty.contains("## Nodes and roles"));
        assert!(!empty.contains("| `check` |"));
        fs::create_dir_all(repo.join("scripts")).unwrap();
        fs::write(repo.join("scripts/check"), "").unwrap();
        fs::write(
            repo.join("config/nodes.json"),
            r#"{"zone-z": {"ssh": "sample-target"}, "area-a": {}}"#,
        )
        .unwrap();
        let nodes = load_nodes(repo);
        let full = render(repo, &nodes, true, false);
        assert!(full.contains("| `check` |"));
        assert!(full.find("`zone-z`").unwrap() < full.find("`area-a`").unwrap());
        assert!(render(repo, &nodes, false, true).contains("| `tatbot check` |"));
        let public = render(repo, &nodes, false, false);
        for private in ["## Nodes and roles", "sample-target", "zone-z", "area-a"] {
            assert!(!public.contains(private));
        }
    }
}
