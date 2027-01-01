//! Resolve and modify the palette on the ROS owner, never the developer's
//! seed. Only owner timestamps and the owner's fitted records are authoritative.
use super::{
    Result, Runner, Target,
    files::Files,
    owner::{self, bad},
    session, stack, status, transport, up,
};
use crate::{EXIT_USAGE, nodes, workspace};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
};

const RECORD: &str = "../calib/palette.json";
const LOAD: &str = "config/palette_load.yaml";
const INPUTS: &str = "../calib/palette.json ../calib/cartridge-xarm.json config/palette_geometry.json config/workspace.yaml config/tools/*.yaml config/palette.yaml config/palette_load.yaml config/inks.yaml";

fn selection(files: &Files, palettes: &Value) -> Result<Value> {
    if let Some(override_) = files.record(RECORD)? {
        if override_["schema"] != "tatbot.palette-fit/1"
            || !override_["revision"].is_string()
            || override_.get("fitted_utc").is_none()
        {
            return Err(bad("not a tatbot.palette-fit/1 record"));
        }
        return Ok(
            json!({"revision":override_["revision"],"source":"override","fitted_utc":override_["fitted_utc"],"note":override_["note"].as_str().unwrap_or_default()}),
        );
    }
    let workspace = files.yaml("config/workspace.yaml")?;
    let cartridge = files.record("../calib/cartridge-xarm.json")?;
    let tool =
        workspace::resolve(workspace.as_object().unwrap(), cartridge.as_ref()).map_err(bad)?;
    let id = tool.id.ok_or_else(|| bad("no known fitted tool"))?;
    let spec = files.yaml(&format!("config/tools/{id}.yaml"))?;
    let kind = spec["kind"]
        .as_str()
        .ok_or_else(|| bad("missing tool kind"))?;
    let revision = owner::serving(palettes, &id, kind)?;
    Ok(json!({"revision":revision,"source":"tool","tool_id":id}))
}

fn registry(files: &Files) -> Result<Value> {
    let registry = files
        .record("config/palette_geometry.json")?
        .ok_or_else(|| bad("missing config/palette_geometry.json"))?;
    if !registry["palettes"].is_object() {
        return Err(bad("missing palettes"));
    }
    Ok(registry["palettes"].clone())
}

fn describe(palettes: &Value, mut source: Value) -> Result<Value> {
    let revision = source["revision"].as_str().unwrap();
    let palette = owner::spec(palettes, revision.to_owned())?;
    let entry = &palettes[revision];
    let relay = &palette.relay;
    if !entry["serves"].is_array() {
        return Err(bad("missing palette kinds"));
    }
    source["serves"] = entry["serves"].clone();
    source["revisions"] = json!(palettes.as_object().unwrap().keys().collect::<Vec<_>>());
    source["relay"] = json!({"role":relay["role"],"estop":relay["estop"],"probe":relay["probe"],
 "probe_touched":relay["probe_touched"],"machine":relay["machine"],"camera":relay["camera"]==true});
    Ok(source)
}

fn data(files: &Files, name: &str) -> Result<Value> {
    let doc = files.yaml(name)?;
    if doc.get("schema_version").is_some_and(|v| *v != 1) {
        return Err(bad(format!("{name}: unsupported schema_version")));
    }
    Ok(doc)
}

struct Size {
    depth: f64,
    standard: Option<f64>,
}
fn size(name: &str, s: &Value) -> Result<Size> {
    let measure = |key: &str| {
        s[key]
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| bad(format!("config/palette.yaml: size {name}: invalid {key}")))
    };
    let wall = measure("wall_m")?;
    let height = measure("height_m")?;
    let bore = measure("diameter_m")? - 2. * wall;
    let depth = height - wall;
    if wall <= 0. || wall >= height / 2. || bore <= 0. {
        return Err(bad(format!(
            "config/palette.yaml: size {name}: wall leaves no cap"
        )));
    }
    let geometric = std::f64::consts::PI * (bore / 2.).powi(2) * depth * 1e9;
    if (geometric - measure("capacity_ul")?).abs() / geometric > 0.05 {
        return Err(bad(format!(
            "config/palette.yaml: size {name}: capacity_ul disagrees with bore volume by more than 5%"
        )));
    }
    Ok(Size {
        depth,
        standard: if s["standard_level_m"].is_null() {
            None
        } else {
            Some(measure("standard_level_m")?)
        },
    })
}
struct Caps {
    sizes: BTreeMap<String, Size>,
    slots: BTreeMap<String, String>,
    load: Value,
}
impl Caps {
    fn new(files: &Files, revision: &str) -> Result<Self> {
        let doc = data(files, "config/palette.yaml")?;
        let sizes = doc["sizes"]
            .as_object()
            .ok_or_else(|| bad("missing cap sizes"))?
            .iter()
            .map(|(k, v)| Ok((k.clone(), size(k, v)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        let mut slots = BTreeMap::new();
        let mut others = BTreeSet::new();
        for (rev, palette) in doc["palettes"].as_object().into_iter().flatten() {
            if rev != revision
                && let Some(m) = palette["slots"].as_object()
            {
                others.extend(m.keys().cloned());
            }
        }
        for source in [&doc["palettes"][revision]["slots"], &doc["slots"]] {
            for (slot, row) in source.as_object().into_iter().flatten() {
                let name = row["size"]
                    .as_str()
                    .filter(|n| sizes.contains_key(*n))
                    .ok_or_else(|| bad(format!("{slot}: unknown cap size")))?;
                if row
                    .get("station")
                    .is_some_and(|s| !matches!(s.as_str(), Some("palette" | "rinse")))
                {
                    return Err(bad(format!("{slot}: invalid station")));
                }
                slots.insert(slot.clone(), name.to_owned());
            }
        }
        if slots.is_empty() {
            return Err(bad("config/palette.yaml: no slots"));
        }
        let mut load = data(files, LOAD)?;
        if load["slots"].is_null() {
            load["slots"] = json!({});
        }
        for (id, row) in load["slots"]
            .as_object()
            .ok_or_else(|| bad("invalid slot load"))?
        {
            if !slots.contains_key(id) && !others.contains(id) {
                return Err(bad(format!(
                    "{LOAD}: {id} is not a slot in config/palette.yaml"
                )));
            }
            if !row.is_object() || !row["fill_ul"].is_null() && !row["fill_ul"].is_number() {
                return Err(bad(format!("{LOAD}: invalid {id} load")));
            }
        }
        Ok(Self { sizes, slots, load })
    }
    fn report(&self) -> Value {
        let mut result = json!({});
        for id in self.slots.keys() {
            let slot = &self.load["slots"][id];
            let ink = slot["ink"]
                .as_str()
                .filter(|s| !s.is_empty() && *s != "none");
            let known = slot.is_object()
                && slot["fill_known"]
                    .as_bool()
                    .unwrap_or(ink.is_none() || !slot["fill_ul"].is_null());
            result[id] = json!({"ink_id":ink,"cap_present":slot["cap_present"],"level_lower_bound_m":slot["level_lower_bound_m"],
 "fill_ul":known.then(||slot["fill_ul"].as_f64().unwrap_or(0.))});
        }
        result
    }
    fn assignments(&self, values: &Value) -> Result<BTreeMap<String, String>> {
        let names: BTreeMap<String, &String> = self.slots.keys().map(|s| (alias(s), s)).collect();
        let mut result = BTreeMap::new();
        for entry in values.as_array().into_iter().flatten() {
            let raw = entry.as_str().unwrap_or_default();
            let (slot, value) = raw.split_once('=').unwrap_or(("", ""));
            let slot = names.get(slot).map_or(slot, |s| s.as_str());
            if value.is_empty()
                || !self.slots.contains_key(slot)
                || result.insert(slot.to_owned(), value.to_owned()).is_some()
            {
                return Err(bad(format!(
                    "{raw:?}: use SLOT=VALUE once per slot, SLOT a cap or one of {}",
                    names.keys().cloned().collect::<Vec<_>>().join(", ")
                )));
            }
        }
        Ok(result)
    }
    fn declare(&mut self, files: &Files, ns: &Value) -> Result<String> {
        let assigned = self.assignments(&ns["caps"])?;
        let levels = self.assignments(&ns["level_mm"])?;
        if assigned.is_empty() || levels.keys().any(|k| !assigned.contains_key(k)) {
            return Err(bad(
                "declare at least one cap; a --level-mm belongs to a cap declared with it",
            ));
        }
        let catalog = data(files, "config/inks.yaml")?;
        for (id, row) in catalog.as_object().unwrap() {
            if row.is_object()
                && (id == "none"
                    || !row["rgb"]
                        .as_array()
                        .is_some_and(|rgb| rgb.len() == 3 && rgb.iter().all(Value::is_number)))
            {
                return Err(bad(format!("config/inks.yaml: invalid ink {id}")));
            }
        }
        for (slot, value) in assigned {
            let size = &self.sizes[&self.slots[&slot]];
            let ink = !matches!(value.as_str(), "absent" | "unknown" | "none");
            let level = if ink {
                let level = match levels.get(&slot) {
                    Some(n) => Some(n.parse::<f64>().map_err(bad)? / 1000.),
                    None => size.standard,
                };
                let v=level.filter(|_|catalog[&value].is_object()).ok_or_else(||bad(format!("{slot}: an ink cap needs a catalog ink and its --level-mm {slot}=HEIGHT")))?;
                if !v.is_finite() || v <= 0. || v >= size.depth {
                    return Err(bad(format!(
                        "{slot}: the level is the ink's height over the inner floor, under the rim"
                    )));
                }
                Some(v)
            } else {
                if levels.contains_key(&slot) {
                    return Err(bad(format!(
                        "{slot}: an unknown, absent or empty cap has no ink level"
                    )));
                }
                None
            };
            self.load["slots"][&slot] = json!({"ink":if ink{value.as_str()}else{"none"},"fill_ul":0.0,"bottle":null,"utc":files.utc,
 "cap_present":(value!="unknown").then_some(value!="absent"),"level_lower_bound_m":level,"fill_known":value=="none"});
        }
        self.load["schema_version"] = json!(1);
        self.load["utc"] = json!(files.utc);
        for slot in self.slots.keys() {
            if self.load["slots"][slot].is_null() {
                self.load["slots"][slot] = json!({"ink":"none","fill_ul":0.0,"bottle":null,"utc":null,"cap_present":null,"level_lower_bound_m":null,"fill_known":false});
            }
        }
        let mut output = String::new();
        for line in files
            .read(LOAD)?
            .lines()
            .take_while(|line| line.starts_with('#') || line.trim().is_empty())
        {
            output.push_str(line);
            output.push('\n');
        }
        emit(&mut output, &self.load, 0)?;
        Ok(output)
    }
}

fn alias(name: &str) -> String {
    if let Some(cap) = name.strip_prefix("inkcap_") {
        format!(
            "{}{}",
            cap.chars().next().unwrap_or_default().to_ascii_uppercase(),
            cap.rsplit('_').next().unwrap_or_default()
        )
    } else {
        name.rsplit('_').next().unwrap_or_default().to_uppercase()
    }
}

// Emit the shared datasheet subset, including double-quoted JSON strings.
// Ordinary YAML emitters use tags and scalar forms these readers do not support.
fn emit(output: &mut String, doc: &Value, depth: usize) -> Result<()> {
    for (name, value) in doc.as_object().unwrap() {
        if name.contains(['\n', '\r', ':', '#']) {
            return Err(bad("invalid keys in palette load"));
        }
        output.push_str(&"  ".repeat(depth));
        output.push_str(name);
        if value.is_object() {
            output.push_str(":\n");
            emit(output, value, depth + 1)?;
        } else {
            output.push_str(&format!(": {value}\n"));
        }
    }
    Ok(())
}

pub(super) fn fitted(r: &mut Runner, t: &Target) -> Result<Option<String>> {
    let Some(files) = Files::fetch(r, t, "palette", INPUTS)? else {
        return Ok(None);
    };
    let palettes = registry(&files)?;
    let desc = describe(&palettes, selection(&files, &palettes)?)?;
    let revision = desc["revision"].as_str().unwrap();
    Caps::new(&files, revision)?;
    Ok(Some(revision.to_owned()))
}

pub(super) fn swapped(r: &mut Runner, before: &str, after: &str) -> Result<bool> {
    if before == after || before.is_empty() || after.is_empty() {
        return Ok(false);
    }
    let doc: Value = serde_json::from_slice(
        &fs::read(r.ctx.repo.join("config/palette_geometry.json")).map_err(bad)?,
    )
    .map_err(bad)?;
    let old = owner::spec(&doc["palettes"], before.into())?.relay;
    let new = owner::spec(&doc["palettes"], after.into())?.relay;
    r.say(&format!(
        "# palette: {before} -> {after}: put {after} on the rig in place of {before}"
    ));
    if old["role"] == new["role"] && old["estop"] == new["estop"] {
        return Ok(false);
    }
    let role = new["role"].as_str().unwrap();
    let relay = transport::owner(&nodes::load_nodes(&r.ctx.repo), role)?;
    let probe = if new["probe"] == "usb" {
        ""
    } else {
        " and `--probe`"
    };
    r.say(&format!("# its e-stop and probe plug into the {role} node ({relay}): `tatbot ros relay-install`{probe} there once, then `tatbot ros up` so the stack reads them"));
    Ok(true)
}

pub(super) fn reload(r: &mut Runner, t: &Target, why: &str) -> Result<()> {
    if r.ctx.dry_run {
        r.say(&format!("# then, if the stack runs: {why}, so it restarts with its own flags, its arms landed first"));
        return Ok(());
    }
    if !r
        .capture(&t.shell(&status::stack_up(t), false), None)?
        .status
        .success()
    {
        r.say("# the stack is not running: `tatbot ros up` starts it with these");
        return Ok(());
    }
    r.say(&format!("# {why}: restarting it with its own flags"));
    let restarted = stack::land_before_stop(r, t, false).and_then(|faulted| {
        stack::restart(r, t)?;
        up::wait(r, t)?;
        Ok(faulted)
    });
    // What the restart was for is saved by now: say so, or its failure reads as the measurement's.
    let faulted = restarted.map_err(|(code, detail)| (code, format!("{why}, and it did not restart: {detail}")))?;
    for arm in faulted {
        stack::land_after_fault(r, t, &arm)?;
    }
    Ok(())
}

fn apply(r: &mut Runner, t: &Target, ns: &Value) -> Result<()> {
    let fit = ns["action"] == "fit";
    let load = ns["action"] == "load";
    if fit && !r.ctx.dry_run {
        session::busy(r, t, "")?;
    }
    let Some(files) = Files::fetch(r, t, "palette", INPUTS)? else {
        return Ok(());
    };
    let caps = ns["caps"].as_array().map_or(&[][..], Vec::as_slice);
    if !load && ns["level_mm"].as_array().is_some_and(|v| !v.is_empty())
        || !fit && !load && !caps.is_empty()
    {
        return Err(bad("cap declarations and levels belong to palette load"));
    }
    let palettes = registry(&files)?;
    let initial = selection(&files, &palettes)?;
    let before = initial["revision"].as_str().unwrap().to_owned();
    let source = if fit {
        let [Value::String(rev)] = caps else {
            return Err((EXIT_USAGE, "palette fit names one palette".into()));
        };
        json!({"revision":rev,"source":"override","note":"tatbot ros palette fit","fitted_utc":files.utc})
    } else {
        initial
    };
    let palette = describe(&palettes, source)?;
    let after = palette["revision"].as_str().unwrap();
    let mut state = Caps::new(&files, after)?;
    if fit {
        let record = json!({"schema":"tatbot.palette-fit/1","revision":after,"note":"tatbot ros palette fit","fitted_utc":files.utc});
        files.replace(
            r,
            t,
            RECORD,
            &format!("{}\n", serde_json::to_string_pretty(&record).map_err(bad)?),
        )?;
    } else if load {
        let contents = state.declare(&files, ns)?;
        files.replace(r, t, LOAD, &contents)?;
    }
    let mut report = json!({"ok":true,"palette":palette,"slots":state.report()});
    if fit {
        report["before"] = json!(before);
        report["after"] = json!(after);
    }
    r.say(&report.to_string());
    if fit && before != after && !swapped(r, &before, after)? {
        reload(r, t, "the stack places the palette it started with")?;
    }
    Ok(())
}

pub(super) fn run(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    match apply(r, t, ns) {
        Ok(()) => Ok(0),
        Err((1, msg)) if ns["action"] != "fit" => {
            r.say(&json!({"ok":false,"message":msg}).to_string());
            Ok(EXIT_USAGE)
        }
        Err(e) => Err(e),
    }
}
