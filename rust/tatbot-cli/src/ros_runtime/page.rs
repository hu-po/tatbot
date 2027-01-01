//! Combine the page watcher samples with the last measured touch transform.
use super::{Result, Runner, Target, owner::bad, transport::tail};
use crate::{EXIT_HW_UNREACHABLE, EXIT_USAGE, ros_plans::general};
use serde_json::{Value, json};

fn number(v: &Value) -> Result<f64> {
    v.as_f64().ok_or_else(|| bad("invalid page sample"))
}
fn round(value: f64, places: usize) -> f64 {
    format!("{value:.places$}").parse().unwrap_or(value)
}

fn relative(setup: &Value, mean: [f64; 3], heading: Option<f64>) -> Result<Value> {
    let used = &setup["used"];
    let mut along = [0.; 2];
    for (r, x) in mean.iter().enumerate() {
        let delta = x / 1000. - number(&used[r][3])?;
        for (c, total) in along.iter_mut().enumerate() {
            *total += number(&used[r][c])? * delta;
        }
    }
    let mut out = json!({"run":setup["run"],"surface_z_mm":round(number(&used[2][3])?*1000.,1),
 "x_mm":round(along[0]*1000.,1),"y_mm":round(along[1]*1000.,1)});
    if let Some(yaw) = heading {
        let placed = number(&used[1][0])?
            .atan2(number(&used[0][0])?)
            .to_degrees();
        out["turn_deg"] = json!(round((yaw - placed + 180.).rem_euclid(360.) - 180., 2));
    }
    Ok(out)
}

fn report(text: &str) -> Result<Option<Value>> {
    let mut setup = Value::Null;
    let mut summary = Value::Null;
    let mut samples = vec![];
    for line in text.lines() {
        if let Some(body) = line.strip_prefix("setup=") {
            setup = serde_json::from_str(body).unwrap_or_default();
        } else if line.starts_with('{') {
            let row: Value = serde_json::from_str(line).map_err(bad)?;
            if let Some(counts) = row.get("summary") {
                summary = counts.clone();
            } else if row["base_xyz_mm"].is_array() {
                samples.push(row);
            }
        }
    }
    if summary.is_null() {
        return Ok(None);
    }
    let mut out = json!({"topic":summary["topic"],"seconds":summary["seconds"],"measured":summary["measured"],"lost":summary["lost"]});
    let Some(last) = samples.last() else {
        return Ok(Some(out));
    };
    let mut mean = [0.; 3];
    let mut spread = 0f64;
    for (axis, total) in mean.iter_mut().enumerate() {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for row in &samples {
            let value = number(&row["base_xyz_mm"][axis])?;
            *total += value;
            min = min.min(value);
            max = max.max(value);
        }
        *total /= samples.len() as f64;
        spread = spread.max(max - min);
    }
    out["base_xyz_mm"] = json!(mean.map(|v| round(v, 1)));
    out["spread_mm"] = json!(round(spread, 2));
    for key in ["marker_count", "marker_ids", "sigma_mm", "age_ms"] {
        out[key] = last[key].clone();
    }
    let heading = last
        .get("base_rpy_deg")
        .map(|r| number(&r[2]))
        .transpose()?;
    if let Some(yaw) = heading {
        out["heading_deg"] = json!(round(yaw, 2));
    }
    if setup["used"].as_array().is_some_and(|v| !v.is_empty()) {
        out["from_setup"] = relative(&setup, mean, heading)?;
    }
    Ok(Some(out))
}

fn render(r: &mut Runner, report: &Value) -> Result<()> {
    let seen = number(&report["measured"])?;
    let count = seen + number(&report["lost"])?;
    let seconds = general(number(&report["seconds"])?);
    let xyz = &report["base_xyz_mm"];
    if xyz.is_null() {
        r.say(&format!("constellation NOT seen: 0 of {count} samples in {seconds} s (covered, out of view, or unregistered)"));
        return Ok(());
    }
    let x = number(&xyz[0])?;
    let y = number(&xyz[1])?;
    let z = number(&xyz[2])?;
    let place = format!(
        "centre {x:.0} mm ahead, {:.0} mm {} of the arm (at {x:.0},{y:.0})",
        y.abs(),
        if y >= 0. { "left" } else { "right" }
    );
    let markers = if report["marker_ids"]
        .as_array()
        .is_some_and(|ids| !ids.is_empty())
    {
        format!(
            ", {} markers {}",
            report["marker_count"],
            report["marker_ids"].to_string().replace(',', ", ")
        )
    } else {
        String::new()
    };
    r.say(&format!("constellation tracked: {seen} of {count} samples in {seconds} s, steady to {:.1} mm{markers}",number(&report["spread_mm"])?));
    let moved = &report["from_setup"];
    if moved.is_null() {
        r.say(&format!(
            "  {place}; no set-up yet, so its height is the overhead's {z:.0} mm, which reads high"
        ));
    } else {
        let turn = moved["turn_deg"]
            .as_f64()
            .map(|v| format!(", {v:+.1} deg"))
            .unwrap_or_default();
        r.say(&format!(
            "  {place}; surface {:.0} mm up (the set-up's; the overhead alone reads {z:.0})",
            number(&moved["surface_z_mm"])?
        ));
        r.say(&format!("  off the set-up page: {:+.1} / {:+.1} mm{turn} (1-3 mm is the set-up's own correction; more means the skin moved)",number(&moved["x_mm"])?,number(&moved["y_mm"])?));
    }
    Ok(())
}

pub(super) fn run(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    let seconds = ns["seconds"]
        .as_f64()
        .filter(|n| n.is_finite() && *n >= 0.)
        .ok_or_else(|| (EXIT_USAGE, "--seconds must be finite and >= 0".into()))?;
    let script = format!(
        r#"source {}/env.sh || exit 1
page=$(ls -1 "${{TATBOT_LOG_ROOT:-$HOME/tatbot-logs}}"/ros-touch/2*/page.json 2>/dev/null | tail -1)
if [ -f "$page" ]; then
  dir=${{page%/*}}
  printf 'touch=%s\0' "${{dir##*/}}"
  cat "$page"
  printf '\0\n'
fi
timeout {} ros2 run tatbot_bridge page_watch --seconds {seconds} --json"#,
        t.root,
        seconds.trunc() + 20.
    );
    let argv = t.shell(&script, false);
    if r.ctx.dry_run {
        r.announce("page", &argv);
        return Ok(0);
    }
    let reply = r.capture(&argv, None)?;
    if reply.status.code() == Some(255) {
        return Err((
            EXIT_HW_UNREACHABLE,
            format!("no answer from {}: {}", t.node, tail(&reply.stderr)),
        ));
    }
    let text = String::from_utf8_lossy(&reply.stdout);
    let mut body = text.as_ref();
    let mut prefix = String::new();
    if let Some((head, rest)) = body.split_once('\0')
        && let Some((doc, samples)) = rest.split_once('\0')
    {
        body = samples;
        if let Some((_, run)) = head.rsplit_once("touch=")
            && let Ok(mut setup) = serde_json::from_str::<Value>(doc)
            && setup.is_object()
        {
            setup["run"] = json!(run);
            prefix = format!("setup={setup}\n");
        }
    }
    let Some(row) = report(&format!("{prefix}{body}"))? else {
        let why = format!(
            "no page on the bus from {}: {}",
            t.node,
            tail(if reply.stderr.is_empty() {
                &reply.stdout
            } else {
                &reply.stderr
            })
        );
        return Err(match reply.status.code() {
            Some(EXIT_HW_UNREACHABLE) => (EXIT_HW_UNREACHABLE, why),
            _ => bad(why),
        });
    };
    if r.ctx.json {
        r.say(&row.to_string());
    } else {
        render(r, &row)?;
    }
    Ok(0)
}
