use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::gates;
use crate::logs;
use crate::tools;
use crate::{Ctx, EXIT_OK, EXIT_TOOL_FAILED, EXIT_USAGE, emit_error};

const INKS_RELPATH: &str = "config/inks.yaml";
const PALETTE_RELPATH: &str = "config/palette.yaml";
const PALETTE_GEOM_RELPATH: &str = "config/palette_geometry.json";
const LOAD_RELPATH: &str = "config/palette_load.yaml";
const INVENTORY_RELPATH: &str = "config/inventory.yaml";

#[derive(Debug, Clone)]
struct CapSize {
    size_id: String,
    capacity_ul: f64,
    usable_frac: f64,
}

#[derive(Debug, Clone)]
struct PaletteSlot {
    slot_id: String,
    size: CapSize,
}

#[derive(Debug, Clone)]
struct SlotLoad {
    ink_id: Option<String>,
    fill_ul: f64,
    cap_present: Option<bool>,
    level_lower_bound_m: Option<f64>,
    fill_known: bool,
}

impl SlotLoad {
    fn dry(&self) -> bool {
        self.ink_id.is_none() || (self.fill_known && self.fill_ul <= 0.0)
    }
}

#[derive(Debug, Default)]
struct ReplaySummary {
    dips: usize,
    contact_mm: f64,
    contact_s: f64,
    stroke_ul: f64,
    ignored: BTreeMap<String, usize>,
}

fn read_yaml(repo: &Path, relpath: &str) -> Result<Map<String, Value>, String> {
    let path = repo.join(relpath);
    let text = fs::read_to_string(&path).map_err(|e| format!("missing {}: {e}", path.display()))?;
    tools::parse_yaml(&text).map_err(|e| format!("{relpath}: {e}"))
}

fn tool_kind_and_ink_mode(repo: &Path, tool_id: &str) -> Result<(String, String), String> {
    let path = repo.join("config/tools").join(format!("{tool_id}.yaml"));
    let text = fs::read_to_string(&path).map_err(|e| format!("missing {}: {e}", path.display()))?;
    let parsed = tools::parse_yaml(&text).map_err(|e| format!("{tool_id}: {e}"))?;
    let kind = parsed
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mode = parsed
        .get("ink")
        .and_then(Value::as_object)
        .and_then(|ink| ink.get("mode"))
        .and_then(Value::as_str)
        .unwrap_or("none")
        .to_string();
    Ok((kind, mode))
}

fn serving_palette(repo: &Path, tool_kind: Option<&str>) -> Option<String> {
    let kind = tool_kind?;
    let geom_text = fs::read_to_string(repo.join(PALETTE_GEOM_RELPATH)).ok()?;
    let geom: Value = serde_json::from_str(&geom_text).ok()?;
    let palettes = geom.get("palettes").and_then(Value::as_object)?;
    for (rev, entry) in palettes {
        if let Some(serves) = entry.get("serves").and_then(Value::as_array)
            && serves.iter().any(|v| v.as_str() == Some(kind))
        {
            return Some(rev.clone());
        }
    }
    None
}

fn load_inks(repo: &Path) -> Result<BTreeMap<String, String>, String> {
    let data = read_yaml(repo, INKS_RELPATH)?;
    let mut out = BTreeMap::new();
    for (k, v) in data {
        if let Value::Object(obj) = v {
            let name = obj
                .get("display_name")
                .and_then(Value::as_str)
                .unwrap_or(&k)
                .to_string();
            out.insert(k, name);
        }
    }
    Ok(out)
}

fn load_palette(repo: &Path, revision: Option<&str>) -> Result<(Vec<PaletteSlot>, BTreeSet<String>), String> {
    let data = read_yaml(repo, PALETTE_RELPATH)?;
    let mut sizes = BTreeMap::new();
    if let Some(Value::Object(raw_sizes)) = data.get("sizes") {
        for (sid, sval) in raw_sizes {
            if let Value::Object(d) = sval {
                sizes.insert(
                    sid.clone(),
                    CapSize {
                        size_id: sid.clone(),
                        capacity_ul: d.get("capacity_ul").and_then(Value::as_f64).unwrap_or(0.0),
                        usable_frac: d.get("usable_frac").and_then(Value::as_f64).unwrap_or(0.7),
                    },
                );
            }
        }
    }
    let mut ordered_slots: Vec<PaletteSlot> = Vec::new();
    let mut seen = BTreeSet::new();
    let mut other_slots = BTreeSet::new();

    if let Some(Value::Object(palettes)) = data.get("palettes") {
        for (rev, entry) in palettes {
            if let Some(Value::Object(pslots)) = entry.get("slots") {
                if Some(rev.as_str()) == revision {
                    for (slot_id, dval) in pslots {
                        if let Some(size_name) = dval.get("size").and_then(Value::as_str)
                            && let Some(sz) = sizes.get(size_name)
                        {
                            seen.insert(slot_id.clone());
                            ordered_slots.push(PaletteSlot {
                                slot_id: slot_id.clone(),
                                size: sz.clone(),
                            });
                        }
                    }
                } else {
                    for slot_id in pslots.keys() {
                        other_slots.insert(slot_id.clone());
                    }
                }
            }
        }
    }
    if let Some(Value::Object(shared_slots)) = data.get("slots") {
        for (slot_id, dval) in shared_slots {
            if seen.contains(slot_id) {
                continue;
            }
            if let Some(size_name) = dval.get("size").and_then(Value::as_str)
                && let Some(sz) = sizes.get(size_name)
            {
                ordered_slots.push(PaletteSlot {
                    slot_id: slot_id.clone(),
                    size: sz.clone(),
                });
            }
        }
    }
    Ok((ordered_slots, other_slots))
}

fn load_palette_load(
    repo: &Path,
    palette: &[PaletteSlot],
    other_slots: &BTreeSet<String>,
) -> Result<BTreeMap<String, SlotLoad>, String> {
    let data = read_yaml(repo, LOAD_RELPATH)?;
    let valid: BTreeSet<&str> = palette.iter().map(|s| s.slot_id.as_str()).collect();
    let mut out = BTreeMap::new();
    if let Some(Value::Object(raw_slots)) = data.get("slots") {
        for (slot_id, dval) in raw_slots {
            if other_slots.contains(slot_id) && !valid.contains(slot_id.as_str()) {
                continue;
            }
            if !valid.contains(slot_id.as_str()) {
                return Err(format!("{LOAD_RELPATH}: {slot_id} is not a slot in {PALETTE_RELPATH}"));
            }
            let d = dval.as_object();
            let raw_ink = d.and_then(|m| m.get("ink")).and_then(Value::as_str);
            let ink_id = match raw_ink {
                None | Some("") | Some("none") => None,
                Some(s) => Some(s.to_string()),
            };
            let fill_val = d.and_then(|m| m.get("fill_ul")).and_then(Value::as_f64);
            let fill_known = d
                .and_then(|m| m.get("fill_known"))
                .and_then(Value::as_bool)
                .unwrap_or_else(|| ink_id.is_none() || fill_val.is_some());
            out.insert(
                slot_id.clone(),
                SlotLoad {
                    ink_id,
                    fill_ul: fill_val.unwrap_or(0.0),
                    cap_present: d.and_then(|m| m.get("cap_present")).and_then(Value::as_bool),
                    level_lower_bound_m: d
                        .and_then(|m| m.get("level_lower_bound_m"))
                        .and_then(Value::as_f64),
                    fill_known,
                },
            );
        }
    }
    for slot in palette {
        out.entry(slot.slot_id.clone()).or_insert(SlotLoad {
            ink_id: None,
            fill_ul: 0.0,
            cap_present: None,
            level_lower_bound_m: None,
            fill_known: false,
        });
    }
    Ok(out)
}

pub fn ledger_path(repo: &Path) -> PathBuf {
    if let Ok(ov) = env::var("TATBOT_INK_LEDGER")
        && !ov.is_empty()
    {
        return gates::expand_tilde(&ov);
    }
    logs::log_root(repo).join("ink").join("ledger.jsonl")
}

fn read_events(
    repo: &Path,
    since: Option<&str>,
    mode_filter: Option<&str>,
) -> Result<(PathBuf, Vec<Map<String, Value>>), String> {
    let primary = ledger_path(repo);
    let mut files = Vec::new();
    if primary.is_file() {
        files.push(primary.clone());
    }
    if let Some(parent) = primary.parent() {
        let remote_dir = parent.join("remote");
        if remote_dir.is_dir()
            && let Ok(rd) = fs::read_dir(&remote_dir)
        {
            let mut remotes: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("jsonl"))
                .collect();
            remotes.sort();
            files.extend(remotes);
        }
    }
    let mut seen = BTreeSet::new();
    let mut events = Vec::new();
    for path in files {
        let file = fs::File::open(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        for (index, line) in BufReader::new(file).split(b'\n').enumerate() {
            let line = line.map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let ev: Map<String, Value> = serde_json::from_slice(&line)
                .map_err(|e| format!("{}:{}: {e}", path.display(), index + 1))?;
            let key = ev
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| serde_json::to_string(&ev).unwrap_or_default());
            if !seen.insert(key) {
                continue;
            }
            if let Some(s) = since {
                let utc = ev.get("utc").and_then(Value::as_str).unwrap_or("");
                if utc < s {
                    continue;
                }
            }
            if let Some(m) = mode_filter
                && ev.get("mode").and_then(Value::as_str) != Some(m)
            {
                continue;
            }
            events.push(ev);
        }
    }
    events.sort_by(|a, b| {
        let ua = a.get("utc").and_then(Value::as_str).unwrap_or("");
        let ub = b.get("utc").and_then(Value::as_str).unwrap_or("");
        ua.cmp(ub)
    });
    Ok((primary, events))
}

fn replay_events(events: &[Map<String, Value>]) -> ReplaySummary {
    let mut r = ReplaySummary::default();
    for ev in events {
        let Some(mode) = ev.get("mode").and_then(Value::as_str) else {
            continue;
        };
        if mode != "real" {
            *r.ignored.entry(mode.to_string()).or_insert(0) += 1;
            continue;
        }
        match ev.get("kind").and_then(Value::as_str) {
            Some("dip") => r.dips += 1,
            Some("stroke") => {
                r.stroke_ul += ev.get("ul").and_then(Value::as_f64).unwrap_or(0.0);
                r.contact_mm += ev.get("contact_mm").and_then(Value::as_f64).unwrap_or(0.0);
                r.contact_s += ev.get("contact_s").and_then(Value::as_f64).unwrap_or(0.0);
            }
            _ => {}
        }
    }
    r
}

fn format_opt_num(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "?".to_string(),
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(f) = n.as_f64() {
                format!("{f:.0}")
            } else {
                "?".to_string()
            }
        }
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    }
}

fn exec_ink_status(ctx: &Ctx, stdout: &mut dyn Write, stderr: &mut dyn Write) -> i32 {
    let inks = match load_inks(&ctx.repo) {
        Ok(i) => i,
        Err(e) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &e, None, stderr),
    };
    let tool = match gates::configured_tool(&ctx.repo) {
        Ok(id) => id,
        Err(e) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &e, None, stderr),
    };
    let tool_info = tool.and_then(|tid| {
        tool_kind_and_ink_mode(&ctx.repo, &tid)
            .ok()
            .map(|(kind, mode)| (tid, kind, mode))
    });
    let revision = match crate::workspace::record(&ctx.repo, "palette.json") {
        Ok(Some(r)) if r["schema"] == "tatbot.palette-fit/1" && r["revision"].is_string() => {
            r["revision"].as_str().map(str::to_owned)
        }
        Ok(Some(_)) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, "invalid palette.json", None, stderr),
        Err(e) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &e, None, stderr),
        Ok(None) => serving_palette(&ctx.repo, tool_info.as_ref().map(|(_, k, _)| k.as_str())),
    };
    let (palette, other_slots) = match load_palette(&ctx.repo, revision.as_deref()) {
        Ok(p) => p,
        Err(e) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &e, None, stderr),
    };
    let load = match load_palette_load(&ctx.repo, &palette, &other_slots) {
        Ok(l) => l,
        Err(e) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &e, None, stderr),
    };
    let inv = match read_yaml(&ctx.repo, INVENTORY_RELPATH) {
        Ok(i) => i,
        Err(e) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &e, None, stderr),
    };
    let (lpath, evs) = match read_events(&ctx.repo, None, None) {
        Ok(e) => e,
        Err(e) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &e, None, stderr),
    };
    let replay = replay_events(&evs);

    match &tool_info {
        Some((tid, _, mode)) => {
            let _ = writeln!(stdout, "fitted tool: {tid}  ink.mode={mode}");
        }
        None => {
            let _ = writeln!(stdout, "fitted tool: unknown");
        }
    }
    let _ = writeln!(stdout, "\npalette ({LOAD_RELPATH}):");
    for slot in &palette {
        let sl = &load[&slot.slot_id];
        let usable = slot.size.capacity_ul * slot.size.usable_frac;
        let state = if !sl.fill_known && sl.cap_present == Some(false) {
            "cap absent".to_string()
        } else if !sl.fill_known && sl.ink_id.is_none() {
            "cap contents unknown".to_string()
        } else if !sl.fill_known
            && let Some(ref ink_id) = sl.ink_id
        {
            let cp = match sl.cap_present {
                Some(true) => "True",
                Some(false) => "False",
                None => "None",
            };
            let lvl = match sl.level_lower_bound_m {
                Some(v) => format!("{v}"),
                None => "None".to_string(),
            };
            format!("{ink_id}: volume unknown, cap present {cp}, measured level {lvl} m")
        } else if sl.dry() {
            "dry".to_string()
        } else {
            let ink_id = sl.ink_id.as_deref().unwrap_or("");
            let name = inks
                .get(ink_id)
                .cloned()
                .unwrap_or_else(|| format!("?{ink_id}"));
            let pct = if usable > 0.0 {
                100.0 * sl.fill_ul / usable
            } else {
                0.0
            };
            format!("{name} {:.0}/{usable:.0} uL ({pct:.0}%)", sl.fill_ul)
        };
        let _ = writeln!(stdout, "  {:<24} {:<6} {state}", slot.slot_id, slot.size.size_id);
    }

    let _ = writeln!(stdout, "\nbottles:");
    if let Some(Value::Object(bottles)) = inv.get("bottles") {
        for (bid, bval) in bottles {
            if let Some(b) = bval.as_object() {
                let ink = b.get("ink").and_then(Value::as_str).unwrap_or("None");
                let rem = match b.get("remaining_ml").and_then(Value::as_f64) {
                    Some(v) => format!("{v:.0}"),
                    None => "?".to_string(),
                };
                let ml = format_opt_num(b.get("ml"));
                let opened = b.get("opened").and_then(Value::as_str).unwrap_or("?");
                let flag = if b.get("retired").and_then(Value::as_bool) == Some(true) {
                    " (retired)"
                } else {
                    ""
                };
                let _ = writeln!(stdout, "  {bid:<24} {ink}: {rem}/{ml} mL, opened {opened}{flag}");
            }
        }
    }

    let _ = writeln!(stdout, "\ncartridges:");
    if let Some(Value::Object(carts)) = inv.get("cartridges") {
        for (cid, cval) in carts {
            if let Some(c) = cval.as_object() {
                let cnt = format_opt_num(c.get("count"));
                let init = format_opt_num(c.get("initial_count"));
                let flag = if c.get("retired").and_then(Value::as_bool) == Some(true) {
                    " (retired)"
                } else {
                    ""
                };
                let label = c
                    .get("needle_code")
                    .and_then(Value::as_str)
                    .or_else(|| c.get("ink").and_then(Value::as_str))
                    .or_else(|| c.get("spec").and_then(Value::as_str))
                    .unwrap_or("None");
                let fits = c.get("fits").and_then(Value::as_str).unwrap_or("-");
                let _ = writeln!(stdout, "  {cid:<24} {label}: {cnt}/{init} fits {fits}{flag}");
            }
        }
    }

    let _ = writeln!(stdout, "\nblank caps:");
    if let Some(Value::Object(caps)) = inv.get("caps") {
        for (kid, cval) in caps {
            if let Some(c) = cval.as_object() {
                let size = c.get("size").and_then(Value::as_str).unwrap_or("None");
                let cnt = format_opt_num(c.get("count"));
                let init = format_opt_num(c.get("initial_count"));
                let _ = writeln!(stdout, "  {kid:<24} {size}: {cnt}/{init}");
            }
        }
    }

    let ignored_str = if replay.ignored.is_empty() {
        "none".to_string()
    } else {
        serde_json::to_string(&replay.ignored).unwrap_or_else(|_| "none".to_string())
    };
    let _ = writeln!(
        stdout,
        "\nledger {}: {} events; real dips {}, real strokes {:.0} mm / {:.0} s = {:.2} uL; ignored {ignored_str}",
        lpath.display(),
        evs.len(),
        replay.dips,
        replay.contact_mm,
        replay.contact_s,
        replay.stroke_ul,
    );
    EXIT_OK
}

#[derive(Default)]
pub(crate) struct StatusArgs {
    ledger: bool,
    mode: Option<String>,
    since: Option<String>,
    limit: usize,
}

pub(crate) fn status_args(args: &[String]) -> Result<StatusArgs, String> {
    let mut query = StatusArgs::default();
    let mut iter = args.iter().map(String::as_str);
    while let Some(token) = iter.next() {
        if token == "--ledger" {
            query.ledger = true;
            continue;
        }
        let (key, inline) = match token.split_once('=') {
            Some((key, value)) => (key, Some(value)),
            None if token.starts_with("-n") && token.len() > 2 => ("-n", Some(&token[2..])),
            None => (token, None),
        };
        if !matches!(key, "--mode" | "--since" | "-n") {
            return Err(format!("unknown ink status option {key:?}"));
        }
        let value = inline.or_else(|| iter.next().filter(|s| !s.starts_with('-')))
            .ok_or_else(|| format!("{key} needs a value"))?;
        match key {
            "--mode" if matches!(value, "real" | "rehearsal" | "sim") => query.mode = Some(value.into()),
            "--mode" => return Err("--mode must be real, rehearsal, or sim".into()),
            "--since" => query.since = Some(value.into()),
            _ => query.limit = value.parse().map_err(|_| "-n needs a nonnegative count")?,
        }
    }
    Ok(query)
}

pub fn exec_status(
    ctx: &Ctx,
    args: &[String],
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let query = match status_args(args) {
        Ok(query) => query,
        Err(e) => return emit_error(ctx.json, EXIT_USAGE, None, &e, None, stderr),
    };
    let StatusArgs { ledger, mode, since, limit } = query;
    if !ledger && mode.is_none() && since.is_none() && limit == 0 {
        return exec_ink_status(ctx, stdout, stderr);
    }
    let (lpath, mut evs) = match read_events(&ctx.repo, since.as_deref(), mode.as_deref()) {
        Ok(r) => r,
        Err(e) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &e, None, stderr),
    };
    if limit > 0 && evs.len() > limit {
        evs = evs.split_off(evs.len() - limit);
    }

    for ev in &evs {
        let utc = ev.get("utc").and_then(Value::as_str).unwrap_or("");
        let node = ev.get("node").and_then(Value::as_str).unwrap_or("");
        let m = ev.get("mode").and_then(Value::as_str).unwrap_or("");
        let kind = ev.get("kind").and_then(Value::as_str).unwrap_or("");
        let mut rest = Map::new();
        for (k, v) in ev {
            if !matches!(k.as_str(), "utc" | "node" | "kind" | "mode") {
                rest.insert(k.clone(), v.clone());
            }
        }
        let rest_str = serde_json::to_string(&rest).unwrap_or_else(|_| "{}".to_string());
        let _ = writeln!(stdout, "{utc} {node:<8} {m:<9} {kind:<15} {rest_str}");
    }
    let _ = writeln!(stdout, "{} events from {}", evs.len(), lpath.display());
    EXIT_OK
}

/// The cap names used by the operator are aliases for slots of the currently
/// fitted palette, including shared slots such as the rinse cup.
pub(crate) fn cap_aliases(repo:&Path)->Result<BTreeMap<String,String>,String>{
    let revision=match crate::workspace::record(repo,"palette.json")?{
        Some(row) if row["schema"]=="tatbot.palette-fit/1"&&row["revision"].is_string()=>row["revision"].as_str().map(str::to_owned),
        Some(_)=>return Err("invalid palette.json".into()),
        None=>{
            let tool=gates::configured_tool(repo)?.and_then(|id|tool_kind_and_ink_mode(repo,&id).ok());
            serving_palette(repo,tool.as_ref().map(|(kind,_)|kind.as_str()))
        }
    };
    let (slots,_)=load_palette(repo,revision.as_deref())?;
    Ok(slots.into_iter().map(|slot|{
        let suffix=slot.slot_id.rsplit('_').next().unwrap_or_default();
        let short=if let Some(size)=slot.slot_id.strip_prefix("inkcap_"){
            format!("{}{suffix}",size.chars().next().unwrap_or_default().to_ascii_uppercase())
        }else{suffix.to_uppercase()};
        (short,slot.slot_id)
    }).collect())
}
