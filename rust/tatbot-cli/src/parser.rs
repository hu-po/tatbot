#[derive(Debug, Clone, Default)]
pub struct Globals {
    pub json: bool,
    pub dry_run: bool,
    pub explain: bool,
    pub no_hop: bool,
    pub quiet: bool,
    pub verbose: bool,
    pub help: bool,
    pub help_all: bool,
    pub version: bool,
    pub on: Option<String>,
    pub ee_tool: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct Invocation {
    pub global_tokens: Vec<String>,
    pub routing_tokens: Vec<String>,
    pub command_tokens: Vec<String>,
    pub passthrough: Vec<String>,
    pub has_passthrough: bool,
}

impl Invocation {
    pub fn remote_tokens(&self) -> Vec<String> {
        let mut out = Vec::new();
        out.extend(self.global_tokens.iter().cloned());
        out.extend(self.command_tokens.iter().cloned());
        if self.has_passthrough {
            out.push("--".to_string());
            out.extend(self.passthrough.iter().cloned());
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct ParsedArgs {
    pub globals: Globals,
    pub noun: Option<String>,
    pub rest: Vec<String>,
    pub invocation: Invocation,
}

#[derive(Debug, Clone)]
pub struct ParseError {
    pub message: String,
    pub json: bool,
}

pub fn split_dashdash(args: &[String]) -> (Vec<String>, Vec<String>) {
    if let Some(pos) = args.iter().position(|t| t == "--") {
        (args[..pos].to_vec(), args[pos + 1..].to_vec())
    } else {
        (args.to_vec(), Vec::new())
    }
}

fn is_bare_global(tok: &str) -> bool {
    matches!(tok, "--json" | "--dry-run" | "--explain" | "--no-hop")
}

fn is_valued_global(key: &str) -> bool {
    matches!(key, "--on" | "--ee-tool")
}

fn set_bare(g: &mut Globals, tok: &str) {
    match tok {
        "--json" => g.json = true,
        "--dry-run" => g.dry_run = true,
        "--explain" => g.explain = true,
        "--no-hop" => g.no_hop = true,
        _ => {}
    }
}

fn take_valued(
    g: &mut Globals,
    err: &mut Option<String>,
    key: &str,
    has_eq: bool,
    eq_val: &str,
    tokens: &[String],
    idx: usize,
) -> usize {
    let mut new_idx = idx;
    let value = if has_eq {
        eq_val.to_string()
    } else if idx + 1 < tokens.len() && !tokens[idx + 1].starts_with('-') {
        new_idx += 1;
        tokens[new_idx].clone()
    } else {
        String::new()
    };
    let slot = match key {
        "--on" => &mut g.on,
        "--ee-tool" => &mut g.ee_tool,
        _ => return new_idx,
    };
    if value.is_empty() {
        err.get_or_insert_with(|| format!("{key} needs a value"));
    } else if let Some(prev) = slot.as_deref()
        && prev != value
    {
        err.get_or_insert_with(|| {
            format!("conflicting {key} values: '{prev}' and '{value}' (state {key} once)")
        });
    } else {
        *slot = Some(value);
    }
    new_idx
}

fn canonical_globals(g: &Globals) -> (Vec<String>, Vec<String>) {
    let mut tokens = Vec::new();
    if g.json {
        tokens.push("--json".to_string());
    }
    if g.dry_run {
        tokens.push("--dry-run".to_string());
    }
    if g.explain {
        tokens.push("--explain".to_string());
    }
    if g.no_hop {
        tokens.push("--no-hop".to_string());
    }
    if g.quiet {
        tokens.push("-q".to_string());
    }
    if g.verbose {
        tokens.push("-v".to_string());
    }
    if let Some(ref tool) = g.ee_tool {
        tokens.push("--ee-tool".to_string());
        tokens.push(tool.clone());
    }
    let routing = if let Some(ref on) = g.on {
        vec!["--on".to_string(), on.clone()]
    } else {
        Vec::new()
    };
    (tokens, routing)
}

// A fixed-arity command option owns its short-flag-shaped operands, even
// when one is spelled like a global. Variadic options end at the next flag.
fn owned_count(noun: Option<&str>, path: &[String], key: &str) -> Option<usize> {
    if !key.starts_with('-') {return None;}
    let verb = crate::registry::matching_verb(crate::registry::all_verbs(), noun?, path)?;
    let direct;
    let row = if crate::direct::owns(verb.noun) {
        direct = {
            let mut row = serde_json::json!({"noun":verb.noun,"verb":verb.verb});
            crate::direct::add_schema(&mut row);
            row
        };
        &direct
    } else {
        crate::options::declaration(&verb.full_name())
    };
    let field = row["arguments"].as_array()?.iter().find(|field|
        field["option_strings"].as_array().is_some_and(|opts|opts.iter().any(|s|s==key))
    )?;
    match &field["nargs"] {
        serde_json::Value::Null => Some(1),
        n => Some(n.as_u64().unwrap_or(0) as usize),
    }
}

pub fn parse_globals(argv: &[String]) -> Result<ParsedArgs, ParseError> {
    let mut g = Globals::default();
    let mut error: Option<String> = None;
    let mut noun: Option<String> = None;
    let mut after_noun: Vec<String> = Vec::new();

    // Scan leading globals before the noun.
    let mut i = 0;
    while i < argv.len() {
        let tok = &argv[i];
        let (key, eq_val, has_eq) = match tok.split_once('=') {
            Some((k, v)) => (k, v, true),
            None => (tok.as_str(), "", false),
        };
        if is_bare_global(tok) {
            set_bare(&mut g, tok);
        } else if tok == "-h" || tok == "--help" {
            g.help = true;
        } else if tok == "--help-all" {
            g.help = true;
            g.help_all = true;
        } else if tok == "--version" {
            g.version = true;
        } else if tok == "-q" {
            g.quiet = true;
        } else if tok == "-v" {
            g.verbose = true;
        } else if is_valued_global(key) {
            i = take_valued(&mut g, &mut error, key, has_eq, eq_val, argv, i);
        } else if tok.starts_with('-') {
            error.get_or_insert_with(|| {
                format!("unknown global flag {tok} (`tatbot --help` lists them)")
            });
            if tok == "--" {
                break;
            }
        } else {
            noun = Some(tok.clone());
            after_noun = argv[i + 1..].to_vec();
            break;
        }
        i += 1;
    }

    let has_passthrough = after_noun.iter().any(|t| t == "--");
    let (head, tail) = split_dashdash(&after_noun);

    let mut kept = Vec::new();
    let mut ownership_error: Option<String> = None;
    let mut j = 0;
    while j < head.len() {
        let tok = &head[j];
        let (key, eq_val, has_eq) = match tok.split_once('=') {
            Some((k, v)) => (k, v, true),
            None => (tok.as_str(), "", false),
        };
        if let Some(count) = owned_count(noun.as_deref(), &kept, key) {
            kept.push(tok.clone());
            j += 1;
            if !has_eq {
                let mut got = 0;
                while got < count && j < head.len() && !head[j].starts_with("--") {
                    kept.push(head[j].clone());
                    j += 1;
                    got += 1;
                }
                if got < count
                    && j < head.len()
                    && (is_bare_global(&head[j])
                        || is_valued_global(
                            head[j].split_once('=').map_or(head[j].as_str(), |(k, _)| k),
                        ))
                {
                    ownership_error.get_or_insert_with(|| {
                        format!("{key} needs a value before the next option")
                    });
                }
            }
            continue;
        }
        if is_valued_global(key) {
            j = take_valued(&mut g, &mut error, key, has_eq, eq_val, &head, j) + 1;
            continue;
        }
        if is_bare_global(tok) {
            set_bare(&mut g, tok);
            j += 1;
            continue;
        }
        if tok == "--help-all" {
            g.help = true;
            g.help_all = true;
            j += 1;
            continue;
        }
        if matches!(tok.as_str(), "-q" | "-v")
            && !noun.as_deref().is_some_and(|n| crate::registry::takes_remainder(n, &kept))
        {
            g.quiet |= tok == "-q";
            g.verbose |= tok == "-v";
            j += 1;
            continue;
        }
        kept.push(tok.clone());
        j += 1;
    }

    if error.is_none()
        && let Some(msg) = ownership_error
        && !g.explain
        && !g.help
        && !head.iter().any(|t| t == "-h" || t == "--help")
    {
        error = Some(msg);
    }

    if let Some(msg) = error {
        return Err(ParseError {
            message: msg,
            json: g.json,
        });
    }

    let (global_tokens, routing_tokens) = canonical_globals(&g);
    let mut command_tokens = Vec::new();
    if let Some(ref n) = noun {
        command_tokens.push(n.clone());
    }
    command_tokens.extend(kept.iter().cloned());

    let mut rest = kept;
    if has_passthrough {
        rest.push("--".to_string());
        rest.extend(tail.iter().cloned());
    }

    Ok(ParsedArgs {
        globals: g,
        noun,
        rest,
        invocation: Invocation {
            global_tokens,
            routing_tokens,
            command_tokens,
            passthrough: tail,
            has_passthrough,
        },
    })
}
