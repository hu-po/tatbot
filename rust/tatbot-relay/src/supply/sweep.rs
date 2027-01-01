//! Use actual read timestamps to estimate periodic current ripple. The
//! supply's own sampling rate is unknown, so this is diagnostic only.
use super::*;

fn round(x: f64, scale: f64) -> f64 {
    (x * scale).round_ties_even() / scale
}
fn ripple(times: &[f64], amps: &[f64]) -> Value {
    let n = amps.len();
    if n < 64 || times[n - 1] <= times[0] {
        return Value::Null;
    }
    let avg = amps.iter().sum::<f64>() / n as f64;
    let top = 0.5 * (n - 1) as f64 / (times[n - 1] - times[0]);
    let mut peaks = Vec::new();
    for k in 0..((top - 20.) / 0.5) as usize {
        let hz = 20. + k as f64 * 0.5;
        let omega = std::f64::consts::TAU * hz;
        let (mut real, mut imag) = (0., 0.);
        for (t, a) in times.iter().zip(amps) {
            let (sin, cos) = (omega * t).sin_cos();
            real += (a - avg) * cos;
            imag += (a - avg) * sin;
        }
        peaks.push((2. * real.hypot(imag) / n as f64, hz));
    }
    peaks.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    let Some(&(strength, hz)) = peaks.last() else {
        return Value::Null;
    };
    let median = peaks[peaks.len() / 2].0;
    json!({"hz":hz,"amps":round(strength,1e5),"over_median":(median>0.).then(||round(strength/median,10.))})
}
fn summarize(target: f64, times: &[f64], samples: &[Reading]) -> Value {
    let amps: Vec<_> = samples.iter().map(|r| r.amps).collect();
    let n = samples.len() as f64;
    let min = samples
        .iter()
        .map(|r| r.volts)
        .fold(f64::INFINITY, f64::min);
    let max = amps.iter().copied().fold(0., f64::max);
    let fault = samples
        .iter()
        .find(|r| r.fault != "none")
        .map_or("none", |r| &r.fault);
    json!({"step":{
        "set_volts":target,"readings":samples.len(),"volts_mean":round(samples.iter().map(|r|r.volts).sum::<f64>()/n,1e4),
        "volts_min":min,"amps_mean":round(amps.iter().sum::<f64>()/n,1e4),"amps_max":max,
        "limited":samples.iter().filter(|r|r.mode=="cc").count(),"fault":fault,"ripple":ripple(times,&amps)
    }})
}
fn period(hz: f64, seconds: Option<f64>) -> Result<D> {
    if !hz.is_finite() || hz <= 0. || seconds.is_some_and(|s| !s.is_finite() || s <= 0.) {
        return Err(failed("invalid recording rate or duration"));
    }
    D::try_from_secs_f64(1. / hz).map_err(failed)
}

impl Supply {
    fn samples(
        &mut self,
        interval: D,
        seconds: Option<f64>,
        mut sample: impl FnMut(f64, Reading) -> Result<()>,
    ) -> Result<()> {
        let start = Instant::now();
        while running() && seconds.is_none_or(|s| start.elapsed().as_secs_f64() < s) {
            let tick = Instant::now();
            sample((tick - start).as_secs_f64(), self.measure()?)?;
            while running() && tick.elapsed() < interval {
                sleep(
                    interval
                        .saturating_sub(tick.elapsed())
                        .min(D::from_millis(20)),
                );
            }
        }
        Ok(())
    }
    pub(super) fn watch(&mut self, hz: f64, seconds: Option<f64>) -> Result<()> {
        self.samples(period(hz, seconds)?, seconds, |t, r| {
            emit(&json!({"t":round(t,1e4),"volts":r.volts,"amps":r.amps,"mode":r.mode}))
        })
    }
    fn hold(&mut self, target: f64, interval: D, dwell: f64, each: bool) -> Result<()> {
        self.apply(
            Set {
                volts: Some(target),
                amps: None,
            },
            Some(true),
        )?;
        let mut times = vec![];
        let mut samples = vec![];
        self.samples(interval,Some(dwell),|t,r|{
            if each {emit(&json!({"set_volts":target,"t":round(t,1e4),"volts":r.volts,"amps":r.amps,"mode":r.mode}))?}
            times.push(t);
            samples.push(r);
            Ok(())
        })?;
        if !samples.is_empty() && running() {
            emit(&summarize(target, &times, &samples))?
        }
        Ok(())
    }
    pub(super) fn sweep(
        &mut self,
        mut volts: Vec<f64>,
        dwell: f64,
        hz: f64,
        each: bool,
    ) -> Result<()> {
        let interval = period(hz, Some(dwell))?;
        if volts
            .iter()
            .any(|v| !v.is_finite() || *v <= 0. || *v > self.max_volts)
        {
            return Err(failed("sweep outside machine voltage range"));
        }
        let before = self.settings()?;
        let r = self.measure()?;
        let beyond: Vec<_> = volts.iter().filter(|v| **v > r.volts_max).collect();
        if !beyond.is_empty() {
            emit(
                &json!({"skipped":{"volts":beyond,"volts_in":r.volts_in,"volts_max":r.volts_max}}),
            )?;
            volts.retain(|v| *v <= r.volts_max);
            if volts.is_empty() {
                return Err(failed(
                    "none of the sweep voltages is within the input range",
                ));
            }
        }
        let result = volts
            .into_iter()
            .take_while(|_| running())
            .try_for_each(|v| self.hold(v, interval, dwell, each));
        // Always restore, including an interrupt, a failed sample or a closed output pipe.
        self.apply(
            Set {
                volts: Some(units(before.mv)),
                amps: None,
            },
            Some(r.on),
        )?;
        result
    }
}
