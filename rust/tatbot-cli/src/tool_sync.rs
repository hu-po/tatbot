use std::io::Write;

use serde_json::Value;

use crate::{Ctx, EXIT_OK, EXIT_TOOL_FAILED, EXIT_USAGE, emit_error};
use crate::{tools, workspace};

fn axis_lean_deg(measured: [f64; 3]) -> Option<f64> {
    let norm =
        (measured[0] * measured[0] + measured[1] * measured[1] + measured[2] * measured[2]).sqrt();
    if norm < 1e-9 {
        return None;
    }
    let cos_ang = (measured[2] / norm).clamp(-1.0, 1.0);
    Some(cos_ang.acos().to_degrees())
}

// Mirror tool_spec.contact_pose_qualification_error. These diagnostics are
// advisory and deliberately separate from the offset and seating checks.
fn qualification_error(
    spec: &tools::ToolSummary,
    receipt: &Value,
    offset_m: f64,
    lean: f64,
) -> Option<String> {
    const MIN_SAMPLES: u64 = 4;
    const MAX_CONDITION: f64 = 50.0;
    const MIN_SPREAD_DEG: f64 = 30.0;
    const RESIDUAL_FLOOR_M: f64 = 0.0015;
    let count = receipt["n_plate"]
        .as_u64()
        .unwrap_or(0)
        .saturating_add(receipt["n_pad"].as_u64().unwrap_or(0));
    if count < MIN_SAMPLES {
        return Some(format!(
            "touch-off has {count} planted poses; need at least {MIN_SAMPLES}"
        ));
    }
    let missing: Vec<_> = ["cond", "residual_mm", "spread_deg"]
        .into_iter()
        .filter(|&key| receipt[key].as_f64().is_none())
        .collect();
    if !missing.is_empty() {
        return Some(format!("touch-off lacks {}", missing.join(", ")));
    }
    let cond = receipt["cond"].as_f64()?;
    let spread = receipt["spread_deg"].as_f64()?;
    let residual_m = receipt["residual_mm"].as_f64()? / 1000.;
    let radius = spec.profile.last()?[1];
    let limit_m = RESIDUAL_FLOOR_M
        .max(radius / 2_f64.sqrt())
        .max(spec.seat_residual_m);
    if cond > MAX_CONDITION {
        Some(format!(
            "touch-off condition number {cond:.1} exceeds {MAX_CONDITION:.1}"
        ))
    } else if spread < MIN_SPREAD_DEG {
        Some(format!(
            "touch-off rotation spread {spread:.1} deg is below {MIN_SPREAD_DEG:.1} deg"
        ))
    } else if residual_m > limit_m {
        Some(format!(
            "touch-off residual {:.3} mm exceeds the tool budget {:.3} mm",
            residual_m * 1000.,
            limit_m * 1000.
        ))
    } else if offset_m > spec.tip_tolerance_m {
        Some(format!(
            "tip offset differs from the datasheet by {:.3} mm (limit {:.3} mm)",
            offset_m * 1000.,
            spec.tip_tolerance_m * 1000.
        ))
    } else if lean > spec.seat_tolerance_deg {
        Some(format!(
            "tip axis leans {lean:.3} deg from the bore (limit {:.3} deg)",
            spec.seat_tolerance_deg
        ))
    } else {
        None
    }
}

fn report_geometry(
    spec: &tools::ToolSummary,
    fitted: &workspace::FittedTool,
    metrics: Option<(f64, f64)>,
    stdout: &mut dyn Write,
) {
    // An explicit override compares against the tip but cannot inherit a
    // different tool's calibration. The working point extends along the
    // measured body axis by the standoff for non-contact tools.
    let measurement = fitted
        .measured
        .zip(metrics)
        .filter(|_| fitted.id.as_deref() == Some(spec.tool_id.as_str()));
    let mut status = if spec.contact {
        "unqualified"
    } else {
        "not-applicable"
    };
    let mut uncertainty = String::new();
    let mut issue = None;
    let mut source = "datasheet-nominal / nominal";
    let mut alignment_m = 0.;
    if let Some((tip, (offset, lean))) = measurement {
        source = "touch-axis-inferred / axis-inferred";
        let standoff = spec.tcp_z_m - spec.tip_z_m;
        let length = |v: [f64; 3]| v[0].hypot(v[1]).hypot(v[2]);
        let scale = 1. + standoff / length(tip);
        alignment_m = (length(tip.map(|x| x * scale - x)) - standoff).abs();
        let receipt = &fitted.touchoff;
        if spec.contact {
            issue = qualification_error(spec, receipt, offset, lean);
        }
        if issue.is_none() {
            status = "pivot-calibrated";
        }
        if let Some(mm) = ["residual_mm", "holdout_mm", "tip_loo_max_mm"]
            .iter()
            .filter_map(|&key| receipt[key].as_f64())
            .reduce(f64::max)
        {
            uncertainty = format!(", uncertainty {mm:.3} mm");
        }
    }
    let _ = writeln!(
        stdout,
        "  body   {source}; endpoint/TCP error {:.3} mm",
        alignment_m * 1000.
    );
    let _ = writeln!(stdout, "  TCP    {status}{uncertainty}");
    if let Some(reason) = issue {
        let _ = writeln!(stdout, "  --  contact qualification: {reason}");
    }
}

pub fn exec_tool_sync(
    ctx: &Ctx,
    verb_args: &[String],
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let mut override_tool = ctx.ee_tool.clone();
    let mut i = 0;
    while i < verb_args.len() {
        let tok = &verb_args[i];
        if tok == "--ee-tool" || tok == "--tool-id" {
            let Some(v) = verb_args.get(i + 1) else {
                return emit_error(
                    ctx.json,
                    EXIT_USAGE,
                    None,
                    &format!("{tok} needs a value"),
                    None,
                    stderr,
                );
            };
            override_tool = Some(v.clone());
            i += 2;
        } else if let Some(v) = tok
            .strip_prefix("--ee-tool=")
            .or_else(|| tok.strip_prefix("--tool-id="))
        {
            override_tool = Some(v.to_string());
            i += 1;
        } else {
            return emit_error(
                ctx.json,
                EXIT_USAGE,
                None,
                &format!("unknown tool sync option {tok:?}"),
                None,
                stderr,
            );
        }
    }

    let fitted = match workspace::read(&ctx.repo) {
        Ok(w) => w.unwrap_or_default(),
        Err(e) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &e, None, stderr),
    };
    let Some(tool_id) = override_tool.as_deref().or(fitted.id.as_deref()) else {
        return emit_error(
            ctx.json,
            EXIT_TOOL_FAILED,
            None,
            "config/workspace.yaml has no tool_id for xarm",
            None,
            stderr,
        );
    };
    let spec = match tools::load_tool(&ctx.repo, tool_id) {
        Ok(s) => s,
        Err(e) => return emit_error(ctx.json, EXIT_TOOL_FAILED, None, &e, None, stderr),
    };
    let rel_path = format!("config/tools/{tool_id}.yaml");
    let tip_tol_m = spec.tip_tolerance_m;
    let seat_tol_deg = spec.seat_tolerance_deg;
    let measured_status = &spec.measured_status;
    let verified = spec.verified();
    let mass_kg = spec.mass_kg;
    let mount = spec.mount.as_deref();

    let mut problems: Vec<String> = Vec::new();
    let measured_tip = fitted.measured;
    let mut tip_summary = None;
    let mut metrics = None;

    if let Some(m) = measured_tip {
        let dx = m[0];
        let dy = m[1];
        let dz = m[2] - spec.tip_z_m;
        let err = (dx * dx + dy * dy + dz * dz).sqrt();
        let Some(lean) = axis_lean_deg(m) else {
            return emit_error(
                ctx.json,
                EXIT_TOOL_FAILED,
                None,
                "measured offset has no direction",
                None,
                stderr,
            );
        };
        metrics = Some((err, lean));
        let line = format!(
            "tip offset sits {:.1} mm from {tool_id}'s nominal {:.0} mm protrusion (tolerance {:.0} mm), leaning {:.1} deg off the bore axis (tolerance {:.0})",
            err * 1000.0,
            spec.tcp_z_m * 1000.0,
            tip_tol_m * 1000.0,
            lean,
            seat_tol_deg
        );
        if err > tip_tol_m || lean > seat_tol_deg {
            problems.push(format!("config/workspace.yaml: {line}"));
        } else {
            tip_summary = Some(line);
        }
    }

    if mount.is_none() {
        problems.push(format!(
            "{rel_path}: mount is none — this tool has no mount on the arm and cannot be fitted, calibrated or flown"
        ));
    }

    let _ = writeln!(stdout, "tool {}", spec.summary());
    let _ = writeln!(
        stdout,
        "  source {rel_path} ({})",
        &spec.sha256[..12.min(spec.sha256.len())]
    );
    let _ = writeln!(
        stdout,
        "  mount  {}",
        mount.unwrap_or("NONE — cannot be fitted")
    );
    if let Some(line) = tip_summary {
        let _ = writeln!(stdout, "  ok  {line}");
    } else if measured_tip.is_none() {
        let _ = writeln!(stdout, "  --  no measured tip offset yet (run a touch-off)");
    }
    report_geometry(&spec, &fitted, metrics, stdout);
    if !verified {
        let _ = writeln!(
            stdout,
            "  --  datasheet measurements are {measured_status}; tip agreement is a check against the recorded nominal dimensions"
        );
    }
    if mass_kg.is_none() {
        let _ = writeln!(stdout, "  --  mass_kg not recorded");
    }
    if !problems.is_empty() {
        let _ = writeln!(stdout, "\nMISMATCH:");
        for p in &problems {
            let _ = writeln!(stdout, "  - {p}");
        }
        return EXIT_TOOL_FAILED;
    }
    let _ = writeln!(stdout, "\nall tool constants agree");
    EXIT_OK
}
