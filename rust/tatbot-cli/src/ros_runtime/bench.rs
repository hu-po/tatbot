//! The supply owner measures the load. Only the ROS owner sends commands
//! to its machine switch. Closing the hold's stdin withdraws that command.
use super::{
    Result, Runner, Target,
    owner::{self, bad},
    relay, status, token,
};
use crate::{
    EXIT_BUSY, EXIT_GATE_REFUSED, EXIT_TOOL_FAILED, EXIT_WRONG_NODE, nodes, ros_plans::general,
    shell_join,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, BufRead, BufReader},
    process::Stdio,
};

fn failure(e: io::Error) -> super::Failure {
    (EXIT_TOOL_FAILED, e.to_string())
}

fn report(r: &mut Runner, data: &str) -> Result<Vec<Value>> {
    let mut steps = Vec::new();
    let rows: Vec<_> = data.lines().filter(|row| row.starts_with('{')).collect();
    if let Some(log) = r.log.as_mut() {
        let path = log.dir.join("bench.jsonl");
        fs::write(&path, format!("{}\n", rows.join("\n"))).map_err(failure)?;
        log.artifact(&path).map_err(failure)?;
    }
    for line in rows {
        let row: Value = serde_json::from_str(line).map_err(bad)?;
        if let Some(step) = row.get("step") {
            steps.push(step.clone());
        }
        if let Some(omitted) = row.get("skipped") {
            r.say(&format!(
                "left out: {} V, more than the supply's {} V input allows ({} V)",
                omitted["volts"], omitted["volts_in"], omitted["volts_max"]
            ));
        }
    }
    r.say("  set V   mean V    min V   mean A    max A   limited   current ripple (unproven as the needle's rate)");
    for step in &steps {
        let field = |obj: &Value, key: &str| {
            obj[key]
                .as_f64()
                .ok_or_else(|| bad(format!("missing numeric {key} in supply report")))
        };
        let row = &step["ripple"];
        let ripple = if row.is_null() {
            "-".to_owned()
        } else {
            format!(
                "{} Hz, {:.0} mA, {}x the median",
                row["hz"],
                field(row, "amps")? * 1e3,
                row["over_median"]
            )
        };
        r.say(&format!(
            "{:7.2} {:8.3} {:8.3} {:8.3} {:8.3}   {}/{}   {ripple}",
            field(step, "set_volts")?,
            field(step, "volts_mean")?,
            field(step, "volts_min")?,
            field(step, "amps_mean")?,
            field(step, "amps_max")?,
            step["limited"],
            step["readings"]
        ));
    }
    Ok(steps)
}

fn sweep(r: &mut Runner, t: &Target, hold: &[String], command: &[String]) -> Result<i32> {
    t.reachable(r)?;
    let mut child = r
        .command(hold)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(failure)?;
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut first = String::new();
    let result = (|| {
        reader.read_line(&mut first).map_err(failure)?;
        r.say(&format!("[hold] {}", first.trim()));
        if first.trim() != "powered" {
            return Err((
                EXIT_GATE_REFUSED,
                format!("the machine did not start: {}", first.trim()),
            ));
        }
        r.step("supply", command, None, true)
    })();
    drop(child.stdin.take());
    for line in reader.lines().map_while(std::result::Result::ok) {
        r.say(&format!("[hold] {line}"));
    }
    let code = child.wait().map_err(failure)?;
    let steps = report(r, &result?)?;
    if !code.success() {
        return Err((
            EXIT_GATE_REFUSED,
            "the machine stopped during the bench (see hold messages)".into(),
        ));
    }
    r.say(&json!({"ok":true,"steps":steps}).to_string());
    Ok(0)
}

pub(super) fn run(r: &mut Runner, t: &Target, ns: &Value) -> Result<i32> {
    let relay = relay::machine_relay(&r.ctx.repo)?;
    let owner = relay::role(&relay)?;
    let supply = relay::target(r, owner, "machine")?;
    let stack = relay::config(&r.ctx.repo)?;
    let machine = &stack["machine"];
    let addr = machine["addr"]
        .as_str()
        .filter(|v| !v.is_empty())
        .map(String::from)
        .or_else(|| owner::role_lan(&nodes::load_nodes(&r.ctx.repo), owner))
        .ok_or_else(|| (EXIT_WRONG_NODE, "the machine switch has no address".into()))?;
    let volts = ns["volts"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("5,6,7,8,9,10,11,12");
    let dwell = if ns["dwell"].is_null() {
        3.
    } else {
        token(&ns["dwell"]).parse::<f64>().map_err(bad)?
    };
    if !dwell.is_finite() || dwell <= 0. {
        return Err(bad("invalid dwell time"));
    }
    let seconds = volts.split(',').count() as f64 * (dwell + 2.5) + 10.;
    let hold_args = vec![
        "--addr".into(),
        addr,
        "--port".into(),
        token(&machine["port"]),
        "--period".into(),
        token(&machine["period_s"]),
        "--confirm".into(),
        token(&machine["confirm_s"]),
        "--seconds".into(),
        general(seconds),
    ];
    let args = vec![
        "sweep".into(),
        "--volts".into(),
        volts.to_owned(),
        "--dwell".into(),
        general(dwell),
        "--readings".into(),
    ];
    let state = r.step(
        "stack",
        &t.host(
            &format!(
                "{} && echo stack=up || echo stack=down",
                status::stack_up(t)
            ),
            false,
        ),
        None,
        true,
    )?;
    if state.contains("stack=up") {
        return Err((EXIT_BUSY,"the stack is up and its session owns the machine switch: 'tatbot ros down', bench, then 'tatbot ros up'".into()));
    }
    let cmd = format!(
        r#"exec "$TATBOT_REPO"/../install/tatbot_session/lib/tatbot_session/machine_hold {}"#,
        shell_join(&hold_args)
    );
    let hold = t.shell(&t.in_env(&cmd), false);
    let measure = supply.host(
        &format!("{}/tatbot-relay supply {}", supply.root, shell_join(&args)),
        false,
    );
    r.announce("hold", &hold);
    if r.ctx.dry_run {
        r.announce("supply", &measure);
        return Ok(0);
    }
    sweep(r, t, &hold, &measure)
}
