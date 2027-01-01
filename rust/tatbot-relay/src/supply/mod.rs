//! DP100 control is independent of the machine switch. Settings writes
//! preserve the selected preset and both trips. A write acknowledgement
//! alone never confirms a change at the output.
mod hid;
mod sweep;
use super::{D, Instant, PathBuf, linux, running, sleep};
use hid::Supply;
use serde_json::{Value, json};
use std::io::{self, Write};

type Result<T> = std::result::Result<T, (i32, String)>;
fn failed(why: impl ToString) -> (i32, String) {
    (1, why.to_string())
}
fn absent(why: impl ToString) -> (i32, String) {
    (5, why.to_string())
}

#[derive(clap::Subcommand)]
pub enum Command {
    /// Control a DP100 via its USB HID interface.
    Supply {
        #[arg(long)]
        device: Option<PathBuf>,
        #[arg(long, default_value_t = 12.)]
        max_volts: f64,
        #[command(subcommand)]
        action: Action,
    },
}
#[derive(clap::Args)]
pub struct Set {
    #[arg(long)]
    volts: Option<f64>,
    #[arg(long)]
    amps: Option<f64>,
}
#[derive(clap::Subcommand)]
pub enum Action {
    Status {
        #[arg(long)]
        json: bool,
    },
    On(Set),
    Off,
    Set(Set),
    Watch {
        #[arg(long, default_value_t = 50.)]
        hz: f64,
        #[arg(long)]
        seconds: Option<f64>,
    },
    Sweep {
        #[arg(long, value_delimiter = ',', required = true)]
        volts: Vec<f64>,
        #[arg(long, default_value_t = 3.)]
        dwell: f64,
        #[arg(long, default_value_t = 500.)]
        hz: f64,
        #[arg(long)]
        readings: bool,
    },
}

fn word(d: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([d[offset], d[offset + 1]])
}
fn units(q: u16) -> f64 {
    q as f64 / 1000.0
}

#[derive(serde::Serialize)]
struct Reading {
    volts_in: f64,
    volts: f64,
    amps: f64,
    volts_max: f64,
    celsius: f64,
    mode: String,
    on: bool,
    fault: String,
}
impl Reading {
    fn decode(d: &[u8]) -> Self {
        let state = d[14] & 0x7f;
        let mode = match state {
            0 => "cc".into(),
            1 => "cv".into(),
            2 => "off".into(),
            _ => format!("mode {}", d[14]),
        };
        let fault = match d[15] {
            0 => "none".to_owned(),
            1 => "over-voltage".to_owned(),
            2 => "over-current".to_owned(),
            5 => "reverse polarity".to_owned(),
            6 => "under-voltage".to_owned(),
            n => format!("fault {n}"),
        };
        Self {
            volts_in: units(word(d, 0)),
            volts: units(word(d, 2)),
            amps: units(word(d, 4)),
            volts_max: units(word(d, 6)),
            celsius: word(d, 8) as f64 / 10.0,
            mode,
            on: state <= 1,
            fault,
        }
    }
    fn followed(&self, on: bool, mv: f64) -> bool {
        if !on || !self.on {
            return self.on == on;
        }
        self.mode == "cv" && (self.volts * 1000.0 - mv).abs() <= 150f64.max(0.02 * mv)
    }
    fn limited(&self, ma: f64) -> bool {
        self.mode == "cc" && self.amps > 0.0 && self.amps * 1000.0 >= ma - 10f64.max(0.05 * ma)
    }
}
struct Settings {
    preset: u8,
    mv: u16,
    ma: u16,
    ovp: u16,
    ocp: u16,
}
impl Settings {
    fn payload(&self, on: bool, mv: f64, ma: f64) -> Vec<u8> {
        let mut out = vec![0x20 | self.preset, u8::from(on)];
        for v in [mv as u16, ma as u16, self.ovp, self.ocp] {
            out.extend(v.to_le_bytes())
        }
        out
    }
}

impl Supply {
    fn info(&mut self) -> Result<Value> {
        let d = self.request(0x10, &[], 40)?;
        let model = d[..16].split(|b| *b == 0).next().unwrap_or_default();
        let name = String::from_utf8_lossy(model)
            .trim_end_matches('�')
            .to_string();
        let serial: String = d[24..36].iter().map(|v| format!("{v:02x}")).collect();
        Ok(
            json!({"model":name,"hardware":format!("{:.1}",word(&d,16) as f64/10.),"firmware":format!("{:.1}",word(&d,18) as f64/10.),"serial":serial,"app_running":word(&d,22)==0xaa}),
        )
    }
    fn measure(&mut self) -> Result<Reading> {
        Ok(Reading::decode(&self.request(0x30, &[], 16)?))
    }
    fn settings(&mut self) -> Result<Settings> {
        let d = self.request(0x35, &[0x80], 10)?;
        Ok(Settings {
            preset: d[0] & 15,
            mv: word(&d, 2),
            ma: word(&d, 4),
            ovp: word(&d, 6),
            ocp: word(&d, 8),
        })
    }
    fn status(&mut self, json: bool) -> Result<()> {
        let s = self.settings()?;
        let info = self.info()?;
        let r = self.measure()?;
        let auto = self.request(0x40, &[], 8)?[7] != 0;
        if json {
            emit(
                &json!({"info":info,"reading":r,"set_volts":units(s.mv),"limit_amps":units(s.ma),"trip_volts":units(s.ovp),"trip_amps":units(s.ocp),"preset":s.preset,"on_at_power_up":auto}),
            )
        } else {
            let text = |k: &str| info[k].as_str().unwrap_or_default();
            println!(
                "{}  hardware {}  firmware {}  serial {}",
                text("model"),
                text("hardware"),
                text("firmware"),
                text("serial")
            );
            println!(
                "output  {}  {:.3} V  {:.3} A  (set {:.2} V, limit {:.2} A)",
                r.mode,
                r.volts,
                r.amps,
                units(s.mv),
                units(s.ma)
            );
            println!(
                "input   {:.2} V, which allows up to {:.2} V out",
                r.volts_in, r.volts_max
            );
            println!(
                "fault   {}   {:.1} C   on at power-up: {}",
                r.fault,
                r.celsius,
                if auto { "yes" } else { "no" }
            );
            Ok(())
        }
    }
    fn settle(&mut self, on: bool, mv: f64, ma: f64) -> Result<Reading> {
        let deadline = Instant::now() + D::from_secs(2);
        let mut held: Option<(Instant, f64)> = None;
        loop {
            let r = self.measure()?;
            let now = Instant::now();
            if r.followed(on, mv) || now >= deadline {
                return Ok(r);
            }
            if !(on && r.limited(ma)) {
                held = None
            } else if let Some((at, v)) = held
                && r.volts * 1000.0 <= v + 20.0
            {
                if now.duration_since(at) >= D::from_millis(300) {
                    return Ok(r);
                }
            } else {
                held = Some((now, r.volts * 1000.0))
            }
            sleep(D::from_millis(20));
        }
    }
    fn apply(&mut self, set: Set, on: Option<bool>) -> Result<Reading> {
        let s = self.settings()?;
        let before = self.measure()?;
        let on = on.unwrap_or(before.on);
        let mv = (set.volts.unwrap_or(units(s.mv)) * 1000.).round_ties_even();
        let ma = (set.amps.unwrap_or(units(s.ma)) * 1000.).round_ties_even();
        if !(mv > 0. && mv <= (self.max_volts * 1000.).round_ties_even()) {
            return Err(failed(format!(
                "{} V is outside this machine's 0 to {} V",
                mv / 1000.,
                self.max_volts
            )));
        }
        if mv > (before.volts_max * 1000.).round_ties_even() {
            return Err(failed(format!(
                "{} V is more than the supply's {} V input allows ({} V)",
                mv / 1000.,
                before.volts_in,
                before.volts_max
            )));
        }
        if !(ma > 0. && ma <= f64::from(s.ocp)) {
            return Err(failed(format!(
                "{} A is outside 0 to the supply's {} A trip",
                ma / 1000.,
                units(s.ocp)
            )));
        }
        let payload = s.payload(on, mv, ma);
        for attempt in 1..=2 {
            if self.request(0x35, &payload, 1)? != [1] {
                return Err(failed("the supply refused the settings"));
            }
            let r = self.settle(on, mv, ma)?;
            if r.followed(on, mv) || (on && r.limited(ma)) {
                return Ok(r);
            }
            if attempt == 2 {
                return Err(failed(format!(
                    "the supply acknowledged twice but reads {}, {} V",
                    r.mode, r.volts
                )));
            }
        }
        unreachable!()
    }
}
fn emit(value: &Value) -> Result<()> {
    writeln!(io::stdout().lock(), "{value}").map_err(failed)
}
fn run(
    Command::Supply {
        device,
        max_volts,
        action,
    }: Command,
) -> Result<()> {
    if !max_volts.is_finite() || max_volts <= 0.0 {
        return Err(failed("invalid maximum voltage"));
    }
    linux::setup(false).map_err(failed)?;
    let mut supply = Supply::open(device, max_volts)?;
    let out = match action {
        Action::Status { json } => return supply.status(json),
        Action::Watch { hz, seconds } => return supply.watch(hz, seconds),
        Action::Sweep {
            volts,
            dwell,
            hz,
            readings,
        } => return supply.sweep(volts, dwell, hz, readings),
        Action::On(set) => supply.apply(set, Some(true))?,
        Action::Set(set) => supply.apply(set, None)?,
        Action::Off => supply.apply(
            Set {
                volts: None,
                amps: None,
            },
            Some(false),
        )?,
    };
    println!("{}  {:.3} V  {:.3} A", out.mode, out.volts, out.amps);
    Ok(())
}
pub fn main(command: Command) {
    if let Err((code, why)) = run(command) {
        eprintln!("tatbot-relay supply: {why}");
        std::process::exit(code)
    }
}
