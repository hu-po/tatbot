use std::collections::BTreeMap;
use std::path::Path;

use crate::nodes::NodeMap;
use crate::registry;

pub const GLOBALS: &[&str] = &[
    "--json",
    "--dry-run",
    "--explain",
    "--on",
    "--ee-tool",
    "--no-hop",
    "--help",
    "--version",
    "-q",
    "-v",
];

fn sh_quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"@%+=:,./-_".contains(&b))
    {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\"'\"'");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn format_assoc_array(name: &str, mapping: &BTreeMap<String, String>) -> String {
    let mut lines = Vec::with_capacity(mapping.len() + 2);
    lines.push(format!("  local -A {name}=("));
    for (key, value) in mapping {
        let k = if key.is_empty() { "_root_" } else { key.as_str() };
        lines.push(format!("    [{}]={}", sh_quote(k), sh_quote(value)));
    }
    lines.push("  )".to_string());
    lines.join("\n")
}

/// Generate a Bash 4+ completion script matching `scripts/lib/tatbot_cli/completion.py`.
pub fn bash(repo: &Path, nmap: &NodeMap) -> String {
    let verbs = registry::available_verbs(repo);
    let mut children_lists: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut flags_map: BTreeMap<String, String> = BTreeMap::new();
    let mut arity_map: BTreeMap<String, String> = BTreeMap::new();
    let mut choices_map: BTreeMap<String, String> = BTreeMap::new();

    flags_map.insert(String::new(), GLOBALS.join("\n"));
    for &g in GLOBALS {
        let ar = if g == "--on" || g == "--ee-tool" {
            "1"
        } else {
            "0"
        };
        arity_map.insert(format!("|{g}"), ar.to_string());
    }
    let node_names: Vec<String> = nmap.keys().cloned().collect();
    choices_map.insert("|--on".to_string(), node_names.join("\n"));

    for v in &verbs {
        let full = v.full_name();
        let parts: Vec<&str> = full.split_whitespace().collect();
        for (i, part) in parts.iter().enumerate() {
            let parent = parts[..i].join(" ");
            let entry = children_lists.entry(parent).or_default();
            if !entry.iter().any(|x| x == part) {
                entry.push((*part).to_string());
            }
        }
        let mut row = crate::options::resolved(repo,&full).into_owned();
        if crate::direct::owns(v.noun) {
            row = serde_json::json!({"noun":v.noun, "verb":v.verb});
            crate::direct::add_schema(&mut row);
        }
        let mut flags = Vec::new();
        for field in row["arguments"].as_array().into_iter().flatten() {
            for flag in field["option_strings"].as_array().into_iter().flatten() {
                let flag = flag.as_str().unwrap();
                flags.push(flag);
                let key = format!("{full}|{flag}");
                let arity = &field["nargs"];
                arity_map.insert(key.clone(), if arity.is_null() { "1".into() } else { crate::workers::scalar(arity) });
                if let Some(choices) = field["choices"].as_array() {
                    choices_map.insert(key, choices.iter().map(crate::workers::scalar).collect::<Vec<_>>().join("\n"));
                }
            }
        }
        flags.extend_from_slice(GLOBALS);
        flags_map.insert(full, flags.join("\n"));
    }

    let children_map: BTreeMap<String, String> = children_lists
        .into_iter()
        .map(|(k, v)| (k, v.join("\n")))
        .collect();

    let body = r#"  local path='' token flag key next word cur="${COMP_WORDS[COMP_CWORD]}"
  local pending=0 pending_key='' i tail=0
  local line="${COMP_LINE:0:COMP_POINT}" retained=''
  line=${line#*"${COMP_WORDS[0]}"}
  COMPREPLY=()
  for ((i=1; i<COMP_CWORD; i++)); do
    token="${COMP_WORDS[i]}"
    line=${line#*"$token"}
    if [[ "$token" == --?* && "$line" == =* && "${COMP_WORDS[i+1]-}" == =* ]]; then
      while (( i < COMP_CWORD )) && [[ -n "$line" && "$line" != [[:space:]]* ]]; do
        i=$((i+1))
        if (( i == COMP_CWORD )); then
          cur="$token$line"
          retained=${cur%"$2"}
          break 2
        fi
        word="${COMP_WORDS[i]}"
        token+="$word"
        line=${line#*"$word"}
      done
    fi
    if [[ "$token" == -- ]]; then tail=1; break; fi
    if [[ "$pending" != 0 ]]; then
      if [[ "$pending" =~ ^[0-9]+$ ]]; then
        pending=$((pending-1)); continue
      elif [[ "$token" != -* ]]; then
        [[ "$pending" == '?' ]] && pending=0
        continue
      else
        pending=0
      fi
    fi
    if [[ "$token" == -* ]]; then
      flag="${token%%=*}"; key="$path|$flag"
      [[ ${arity[$key]+present} ]] || key="|$flag"
      if [[ ${arity[$key]+present} && "$token" != *=* ]]; then
        pending="${arity[$key]}"; pending_key="$key"
      fi
      continue
    fi
    next="${children[${path:-_root_}]-}"
    while IFS= read -r word; do
      if [[ -n "$word" && "$word" == "$token" ]]; then
        path="${path:+$path }$word"; break
      fi
    done <<< "$next"
  done
  next=''
  local prefix=''
  if (( ! tail )); then
    if [[ "$cur" == --*=* ]]; then
      flag="${cur%%=*}"; key="$path|$flag"
      [[ ${arity[$key]+present} ]] || key="|$flag"
      next="${choices[$key]-}"
      prefix="$flag="; cur="${cur#*=}"
    elif [[ "$pending" != 0 ]]; then
      next="${choices[$pending_key]-}"
    elif [[ "$cur" == -* ]]; then
      next="${flags[${path:-_root_}]-}"
      [[ -n "$next" ]] || next="${flags[_root_]}"
    else
      next="${children[${path:-_root_}]-}"
    fi
  fi
  if [[ -n "$next" ]]; then
    while IFS= read -r word; do
      [[ -n "$word" && "$word" == "$cur"* ]] && COMPREPLY+=("$prefix$word")
    done <<< "$next"
  else
    while IFS= read -r word; do COMPREPLY+=("$prefix$word"); done < <(compgen -f -- "$cur")
    compopt -o filenames 2>/dev/null || true
  fi
  if [[ -n "$retained" ]]; then COMPREPLY=("${COMPREPLY[@]#"$retained"}"); fi
}
complete -F _tatbot_complete tatbot"#;

    [
        "# Generated by tatbot completion bash. Source explicitly; no startup file is edited."
            .to_string(),
        "# Bash 4+; completion uses only shell builtins and filename lookup.".to_string(),
        "_tatbot_complete() {".to_string(),
        format_assoc_array("children", &children_map),
        format_assoc_array("flags", &flags_map),
        format_assoc_array("arity", &arity_map),
        format_assoc_array("choices", &choices_map),
        body.to_string(),
    ]
    .join("\n")
}
