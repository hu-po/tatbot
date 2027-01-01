//! The owner's imaging module observes and fits the constellation. This layer
//! selects the site, passes the requested measurements and reports the result.
//! Offline status queries (`status --seconds 0`) read the owner's stored
//! constellation records and limb-watch state directly without ROS or Python.
use super::{
    Result, Runner, Target,
    cartridge::show,
    files::Files,
    owner::{self, bad},
};
use crate::ros_plans::general;
use serde_json::{Map, Value, json};

const SCHEMA: &str = "tatbot.limb-constellation/1";
const STATUS_INPUTS: &str =
    r#"config/fiducials.json "$HOME"/tatbot-ros/calib/constellations/*.json "$HOME"/tatbot-ros/run/limb-watch.json"#;
const WATCH_EXTRA: &str = r#"watch_running=0
if [ -f "$HOME/tatbot-ros/run/limb-watch.pid" ]; then
  raw=$(cat -- "$HOME/tatbot-ros/run/limb-watch.pid" 2>/dev/null || true)
  if [[ "$raw" =~ ^[[:space:]]*0*([1-9][0-9]{0,8})[[:space:]]*$ ]]; then
    pid="${BASH_REMATCH[1]}"
    if [ -r "/proc/$pid/cmdline" ]; then
      cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
      case "$cmd" in
        *ros_constellation*watch-run*|*watch-run*ros_constellation*) watch_running=1 ;;
      esac
    fi
  fi
fi
printf '@home\0%s\0@now_s\0%s\0@watch_running\0%s\0' "$HOME" "$(date +%s.%3N)" "$watch_running"
"#;

fn site_slug(site: &str) -> Result<String> {
    let mut slug = String::new();
    let mut dash = false;
    for ch in site.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            if dash && !slug.is_empty() {
                slug.push('-');
            }
            slug.push(ch);
            dash = false;
        } else {
            dash = true;
        }
    }
    if slug.is_empty() {
        return Err(bad("a constellation needs a site"));
    }
    Ok(slug)
}

fn validate_fiducials(files: &Files) -> Result<()> {
    let doc = files
        .record("config/fiducials.json")?
        .ok_or_else(|| bad("missing config/fiducials.json on the ROS owner"))?;
    let Some(root) = doc.as_object() else {
        return Err(bad("config/fiducials.json: expected a JSON object"));
    };
    if let Some(cfg) = root.get("constellation").filter(|v| !v.is_null()) {
        let Some(cfg) = cfg.as_object() else {
            return Err(bad("config/fiducials.json: constellation must be an object"));
        };
        if let Some(ranges) = cfg.get("id_ranges").filter(|v| !v.is_null()) {
            let Some(arr) = ranges.as_array() else {
                return Err(bad("config/fiducials.json: id_ranges must be a list"));
            };
            for pair in arr {
                let Some(items) = pair.as_array().filter(|p| p.len() == 2) else {
                    return Err(bad("config/fiducials.json: id_ranges entries must be [lo, hi]"));
                };
                if !items.iter().all(|v| v.as_i64().is_some()) {
                    return Err(bad("config/fiducials.json: id_ranges bounds must be integers"));
                }
            }
        }
        if let Some(excluded) = cfg.get("excluded_ids").filter(|v| !v.is_null()) {
            let Some(arr) = excluded.as_array() else {
                return Err(bad("config/fiducials.json: excluded_ids must be a list"));
            };
            if !arr.iter().all(|v| v.as_i64().is_some()) {
                return Err(bad("config/fiducials.json: excluded_ids entries must be integers"));
            }
        }
        if let Some(edges) = cfg.get("edge_sizes_m").filter(|v| !v.is_null()) {
            let Some(arr) = edges.as_array() else {
                return Err(bad("config/fiducials.json: edge_sizes_m must be a list"));
            };
            if !arr.iter().all(|v| v.as_f64().is_some_and(f64::is_finite)) {
                return Err(bad("config/fiducials.json: edge_sizes_m entries must be finite numbers"));
            }
        }
    }
    if let Some(targets) = root.get("targets").filter(|v| !v.is_null()) {
        let Some(map) = targets.as_object() else {
            return Err(bad("config/fiducials.json: targets must be an object"));
        };
        for target in map.values() {
            let Some(obj) = target.as_object() else {
                return Err(bad("config/fiducials.json: target must be an object"));
            };
            if let Some(ids) = obj.get("ids").filter(|v| !v.is_null()) {
                let Some(arr) = ids.as_array() else {
                    return Err(bad("config/fiducials.json: target ids must be a list"));
                };
                if !arr.iter().all(|v| v.as_i64().is_some()) {
                    return Err(bad("config/fiducials.json: target ids must be integers"));
                }
            }
        }
    }
    Ok(())
}

fn parse_constellation_record(text: &str) -> Option<Map<String, Value>> {
    let Value::Object(map) = serde_json::from_str::<Value>(text).ok()? else {
        return None;
    };
    (map.get("schema").and_then(Value::as_str) == Some(SCHEMA)).then_some(map)
}

fn summarize_offline(record: &Map<String, Value>) -> Value {
    let measured = record.get("measured").and_then(Value::as_object);
    let patches_val = record.get("patches").cloned().unwrap_or(Value::Null);
    let now_patches: Vec<Value> = patches_val
        .as_array()
        .into_iter()
        .flatten()
        .map(|p| json!({"stickers": p, "in_view": []}))
        .collect();
    json!({
        "enrolled_utc": record.get("enrolled_utc").cloned().unwrap_or(Value::Null),
        "patches": patches_val,
        "ends": record.get("ends").cloned().unwrap_or(Value::Null),
        "span_mm": record.get("span_mm").cloned().unwrap_or(Value::Null),
        "measured_utc": measured.and_then(|m| m.get("measured_utc")).cloned().unwrap_or(Value::Null),
        "clear_mm": measured.and_then(|m| m.get("clear_mm")).cloned().unwrap_or(Value::Null),
        "limb_deg": null,
        "stickers_deg": null,
        "tracked_deg": null,
        "now": {
            "frames": 0,
            "patches": now_patches,
            "others": [],
        },
    })
}

fn read_watch(files: &Files, home: &str) -> Result<Value> {
    let path = format!("{home}/tatbot-ros/run/limb-watch.json");
    let Some(text) = files.opt_read(&path) else {
        return Ok(Value::Null);
    };
    let Ok(parsed) = serde_json::from_str::<Value>(text) else {
        return Ok(Value::Null);
    };
    let Value::Object(mut status) = parsed else {
        return Err(bad("limb-watch.json: expected a JSON object"));
    };
    let at = match status.get("at") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => 0.0,
        Some(Value::Number(n)) => n
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| bad("limb-watch.json: invalid at timestamp"))?,
        Some(Value::String(s)) if s.is_empty() => 0.0,
        Some(Value::String(s)) => s
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| bad("limb-watch.json: invalid at timestamp"))?,
        Some(_) => return Err(bad("limb-watch.json: invalid at timestamp")),
    };
    let now_s = files
        .read("@now_s")?
        .trim()
        .parse::<f64>()
        .map_err(|e| bad(format!("invalid owner clock: {e}")))?;
    let mut age_s = ((now_s - at) * 10.0).round() / 10.0;
    if age_s == 0.0 {
        age_s = 0.0;
    }
    let running = files.opt_read("@watch_running") == Some("1");
    status.insert("age_s".into(), json!(age_s));
    status.insert("running".into(), json!(running));
    Ok(Value::Object(status))
}

fn status_offline(r: &mut Runner, t: &Target, ns: &Value) -> Result<Value> {
    let Some(files) = Files::fetch_with(r, t, "constellation", STATUS_INPUTS, WATCH_EXTRA)? else {
        return Ok(Value::Null);
    };
    validate_fiducials(&files)?;
    let home = files.read("@home")?;
    let store_prefix = format!("{home}/tatbot-ros/calib/constellations/");
    let site_filter = ns["site"].as_str().unwrap_or_default();
    let mut kept = Map::new();
    if !site_filter.is_empty() {
        let slug = site_slug(site_filter)?;
        let path = format!("{store_prefix}{slug}.json");
        let entry = files
            .opt_read(&path)
            .and_then(parse_constellation_record)
            .map(|rec| summarize_offline(&rec))
            .unwrap_or(Value::Null);
        kept.insert(site_filter.to_owned(), entry);
    } else {
        for (stem, text) in files.matching(&store_prefix, ".json") {
            if let Some(record) = parse_constellation_record(text) {
                let name = record
                    .get("site")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(stem);
                kept.insert(name.to_owned(), summarize_offline(&record));
            } else {
                kept.insert(stem.to_owned(), Value::Null);
            }
        }
    }
    let watch = read_watch(&files, home)?;
    Ok(json!({
        "ok": true,
        "action": "status",
        "sites": Value::Object(kept),
        "in_view": [],
        "watch": watch,
    }))
}

fn list(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}
fn names(v: &Value) -> String {
    list(v).iter().map(show).collect::<Vec<_>>().join(", ")
}
fn patches(v: &Value) -> String {
    list(v).iter().map(names).collect::<Vec<_>>().join(" | ")
}
fn number(v: &Value) -> String {
    v.as_f64().map(general).unwrap_or_else(|| show(v))
}

fn measured(r: &mut Runner, site: &str, v: &Value) {
    let spread = v["spread_mm"]
        .as_object()
        .into_iter()
        .flat_map(|m| m.values())
        .filter_map(Value::as_f64)
        .collect::<Vec<_>>();
    let clear = if v["clear_mm"].is_null() {
        String::new()
    } else {
        format!(
            "; {} mm of clear skin between the patches along the limb",
            number(&v["clear_mm"])
        )
    };
    r.say(&format!(
        "{site}: measured {} stickers over {} frames, still to {:.1} mm{clear}",
        spread.len(),
        show(&v["frames"]),
        spread.into_iter().fold(0., f64::max)
    ));
    let prior = &v["prior"];
    if !prior["surface"].is_null() && prior["surface"] != false {
        let rise = prior["sticker_rise_mm"]
            .as_object()
            .into_iter()
            .flat_map(|m| m.values())
            .filter_map(Value::as_f64)
            .collect::<Vec<_>>();
        let text = if rise.is_empty() {
            "no sticker over a measured cell".into()
        } else {
            format!(
                "they sit {:+.1} to {:+.1} mm from the skin under them",
                rise.iter().copied().fold(f64::INFINITY, f64::min),
                rise.into_iter().fold(f64::NEG_INFINITY, f64::max)
            )
        };
        r.say(&format!("  prior: the skin's height field covers {:.0}% of the limb's axis band, moved {:+.1} mm onto the stickers; {text}",100.*prior["coverage"].as_f64().unwrap_or_default(),prior["surface_shift_mm"].as_f64().unwrap_or_default()));
    }
    if !list(&v["unseen"]).is_empty() {
        r.say(&format!(
            "  turned from the overhead here: {} (a set-up needs one of each patch)",
            names(&v["unseen"])
        ));
    }
}

fn status(r: &mut Runner, v: &Value) {
    let seen = names(&v["in_view"]);
    r.say(&format!(
        "the overhead sees {} now",
        if seen.is_empty() { "no sticker" } else { &seen }
    ));
    let watch = &v["watch"];
    if watch.is_object() {
        let active = if watch["running"] == true {
            "running"
        } else {
            "not running"
        };
        let note = watch["note"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(|s| format!(": {s}"))
            .unwrap_or_default();
        let tags = if list(&watch["stickers"]).is_empty() {
            String::new()
        } else {
            format!("; stickers {}", names(&watch["stickers"]))
        };
        r.say(&format!(
            "the limb watch ({active}, {} s ago): {} {}{note}{tags}",
            show(&watch["age_s"]),
            show(&watch["site"]),
            show(&watch["state"])
        ));
    }
    for (site, kept) in v["sites"].as_object().into_iter().flatten() {
        if kept.is_null() {
            r.say(&format!("{site}: nothing kept"));
            continue;
        }
        let mut detail = if let Some(when) = kept["measured_utc"].as_str().filter(|s| !s.is_empty())
        {
            format!(
                "measured {when} ({} mm clear between the patches)",
                show(&kept["clear_mm"])
            )
        } else {
            "not measured".into()
        };
        for (key, words) in [
            ("limb_deg", "lies at"),
            ("tracked_deg", "the body tracker has it lying at"),
        ] {
            if !kept[key].is_null() {
                detail += &format!("; {words} {} deg on the page", number(&kept[key]));
            }
        }
        r.say(&format!(
            "{site}: patches {}; enrolled {}, {detail}",
            patches(&kept["patches"]),
            show(&kept["enrolled_utc"])
        ));
        for patch in list(&kept["now"]["patches"]) {
            let seen = names(&patch["in_view"]);
            r.say(&format!(
                "  patch {}: in view now {}",
                names(&patch["stickers"]),
                if seen.is_empty() { "none" } else { &seen }
            ));
        }
    }
}

fn render(r: &mut Runner, v: &Value) {
    let site = show(&v["site"]);
    let record = &v["record"];
    match v["action"].as_str().unwrap_or_default(){
 "status"=>status(r,v),
 "forget"=>r.say(&format!("{site}: {}",if v["forgot"]==true{"forgotten"}else{"nothing was kept"})),
 "watch"=>{
 let forgot=if list(&v["forgot"]).is_empty(){String::new()}else{format!("; forgot {}",names(&v["forgot"]))};
 r.say(&format!("watching for {site}'s limb (pid {}, log {}){forgot}",show(&v["pid"]),show(&v["log"])));
 }
 "unwatch"=>r.say(&format!("the limb watch {}",if v["stopped"]==true{"stopped"}else{"was not running"})),
 "patch"=>r.say(&format!("bare skin at {},{} mm from the crown, {} deg down a head of {} mm radius; its page for `ros compile --constellation`: --json",number(&v["at_mm"][0]),number(&v["at_mm"][1]),number(&v["tilt_deg"]),number(&v["radius_mm"]))),
 "enroll"=>{
 let ends=if list(&record["ends"]).is_empty(){"; one patch: the page goes in the clear skin it surrounds".into()}else{format!("; its ends {} and {}, {} mm apart",show(&record["ends"][0]),show(&record["ends"][1]),show(&record["span_mm"]))};
 r.say(&format!("{site}: enrolled {} stickers over {} frames, patches {}{ends}",list(&record["stickers"]).len(),show(&record["frames"]),patches(&record["patches"])));
 for (key,why) in [("strays","apart from the limb"),("noise","read only in passing")]{
 if !list(&record[key]).is_empty(){r.say(&format!("  left out, {why}: {}",names(&record[key])));}
 }
 r.say(&format!("  next: hold the limb still where it will be drawn on, then tatbot ros constellation measure --site {site}"));
 }
 _=>measured(r,&site,&record["measured"])
 }
}

pub(super) fn run(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    if ns["action"] == "status" && ns["seconds"].as_f64().is_some_and(|s| s <= 0.0) {
        let row = status_offline(r, t, ns)?;
        if !row.is_null() {
            if r.ctx.json {
                r.say(&row.to_string());
            } else {
                render(r, &row);
            }
        }
        return Ok(0);
    }
    let mut args = vec![show(&ns["action"])];
    for key in ["site", "seconds", "drop", "width_mm", "height_mm"] {
        if matches!(key, "width_mm" | "height_mm") && ns["action"] != "patch" {
            continue;
        }
        if !ns[key].is_null() && ns[key] != "" {
            args.extend([format!("--{}", key.replace('_', "-")), number(&ns[key])]);
        }
    }
    if ns["fresh"] == true {
        args.push("--fresh".into());
    }
    let row = owner::report(r, t, "constellation", &args)?;
    if !row.is_null() {
        if r.ctx.json {
            r.say(&row.to_string());
        } else {
            render(r, &row);
        }
    }
    Ok(0)
}
