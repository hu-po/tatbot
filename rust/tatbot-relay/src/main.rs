//! Each instance owns one input or one output. No ROS, Python or fleet
//! configuration is required on the relay node.
mod linux;
mod protocol;
mod supply;
use clap::{Parser, ValueEnum};
use linux::{Line, Mode, ns, poll, running};
use protocol::{Framer, MAX_FRAME, Machine, Probe, probe_frame};
use std::{
    fs,
    io::{self, Read},
    net::{Ipv4Addr, SocketAddr, SocketAddrV4, ToSocketAddrs, UdpSocket},
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    thread::sleep,
    time::{Duration as D, Instant},
};

#[derive(Clone, Copy, ValueEnum)]
enum Level {
    High,
    Low,
}
#[derive(Parser)]
#[command(subcommand_negates_reqs = true, args_conflicts_with_subcommands = true)]
#[command(about="Relay EST1/PRB1 frames, a machine switch or station drawing keys",group=clap::ArgGroup::new("source").args(["device","gpio","machine","probe","keys"]))]
struct Args {
    #[command(subcommand)]
    command: Option<supply::Command>,
    #[arg(long)]
    device: Option<PathBuf>,
    #[arg(long)]
    gpio: Option<String>,
    #[arg(long)]
    probe: Option<String>,
    #[arg(long, value_enum)]
    probe_touched: Option<Level>,
    #[arg(long, requires = "from", conflicts_with = "dest")]
    machine: Option<String>,
    #[arg(long, requires = "machine")]
    from: Option<Ipv4Addr>,
    #[arg(long, default_value_t = 7642)]
    listen: u16,
    #[arg(long, default_value_t = 7643)]
    estop_port: u16,
    #[arg(long,default_value="0.2",value_parser=timeout)]
    timeout: D,
    #[arg(long)]
    keys: bool,
    #[arg(long,value_parser=destination,required_unless_present="machine")]
    dest: Vec<SocketAddrV4>,
    #[arg(long,value_parser=destination)]
    probe_dest: Vec<SocketAddrV4>,
    #[arg(long,default_value_t=Ipv4Addr::UNSPECIFIED)]
    bind: Ipv4Addr,
}
fn destination(s: &str) -> Result<SocketAddrV4, String> {
    s.to_socket_addrs()
        .map_err(|e| e.to_string())?
        .find_map(|addr| match addr {
            SocketAddr::V4(addr) if addr.port() != 0 => Some(addr),
            _ => None,
        })
        .ok_or_else(|| format!("expected IPv4 host:port, got {s}"))
}
fn timeout(s: &str) -> Result<D, String> {
    s.parse()
        .ok()
        .and_then(|v| D::try_from_secs_f64(v).ok())
        .filter(|t| !t.is_zero())
        .ok_or_else(|| "expected a positive finite timeout".into())
}

struct Outputs(Vec<(UdpSocket, SocketAddrV4)>);
impl Outputs {
    fn new(dest: &[SocketAddrV4], bind: Ipv4Addr) -> io::Result<Self> {
        let mut sockets = Vec::new();
        for (i, &target) in dest.iter().enumerate() {
            if dest[..i].contains(&target) {
                return Err(io::Error::other("duplicate destination"));
            }
            let sock = UdpSocket::bind((bind, 0))?;
            sock.set_nonblocking(true)?;
            sockets.push((sock, target));
        }
        Ok(Self(sockets))
    }
    fn send(&self, frame: &[u8]) {
        // A blocked neighbour queue must never hold up another reader.
        for (socket, addr) in &self.0 {
            let _ = socket.send_to(frame, addr);
        }
    }
}

fn serial(path: &Path, out: &Outputs, probe_out: &Outputs, invert: bool) -> io::Result<()> {
    let mut fd = linux::open(path, true)?;
    let mut serial = Framer::default();
    let mut probe = Probe::default();
    let mut buf = [0; 256];
    let mut last = None::<Instant>;
    let mut held = false;
    while running() {
        let before = Instant::now();
        let ready = poll(&[fd.as_raw_fd()], D::from_millis(500))?;
        held |= before.elapsed() > D::from_millis(575);
        if !ready[0] {
            continue;
        }
        let n = fd.read(&mut buf)?;
        if n == 0 {
            return Err(io::Error::other("serial input closed"));
        }
        let now = ns()?;
        serial.feed(&buf[..n], |line| {
            if line.starts_with(b"PRB1 ") {
                if let Some(frame) = probe.serial(line, invert, now) {
                    probe_out.send(frame.as_bytes());
                }
            } else {
                out.send(line);
                if let Some(prev) = last.replace(Instant::now())
                    && prev.elapsed() > D::from_millis(150)
                {
                    eprintln!(
                        "no e-stop line for {:.2} s: {}",
                        prev.elapsed().as_secs_f64(),
                        if held {
                            "this computer held the relay up"
                        } else {
                            "the device sent nothing"
                        }
                    );
                }
                held = false;
            }
        });
    }
    Ok(())
}

fn gpio(name: &str, out: &Outputs, seq: &mut u64) -> io::Result<()> {
    let line = Line::request(name, Mode::Button)?;
    let mut deadline = Instant::now();
    while running() {
        out.send(format!("EST1 {seq} {}\n", u8::from(!line.high()?)).as_bytes());
        *seq += 1;
        deadline += D::from_millis(10);
        if let Some(left) = deadline.checked_duration_since(Instant::now()) {
            sleep(left)
        } else {
            deadline = Instant::now();
        }
    }
    Ok(())
}

fn probe(name: &str, out: &Outputs, seq: &mut u64, touched_high: bool) -> io::Result<()> {
    let mut line = Line::request(name, Mode::Probe)?;
    let mut emit = |high: bool, edge: u64| -> io::Result<()> {
        out.send(probe_frame(*seq, high == touched_high, edge, ns()?).as_bytes());
        *seq += 1;
        Ok(())
    };
    let mut edge = 0;
    let mut due = Instant::now();
    while running() {
        if poll(
            &[line.as_raw_fd()],
            due.saturating_duration_since(Instant::now()),
        )?[0]
        {
            for (stamp, high) in line.edges()? {
                edge = stamp;
                emit(high, edge)?;
            }
        } else {
            emit(line.high()?, edge)?;
            due = Instant::now() + D::from_millis(20);
        }
    }
    Ok(())
}

fn serve_machine(
    cmd: &UdpSocket,
    est: &UdpSocket,
    source: Ipv4Addr,
    age: D,
    mut write: impl FnMut(bool) -> io::Result<()>,
    active: impl Fn() -> bool,
) -> io::Result<()> {
    let start = Instant::now();
    let mut gate = Machine::new(age);
    let mut buf = [0; MAX_FRAME + 1];
    let mut on = false;
    write(false)?;
    while active() {
        let ready = poll(&[est.as_raw_fd(), cmd.as_raw_fd()], D::from_millis(5))?;
        let now = start.elapsed();
        if ready[0] {
            let n = est.recv(&mut buf)?;
            gate.heartbeat(&buf[..n], now);
        }
        let mut reply = None;
        if ready[1] {
            let (n, sender) = cmd.recv_from(&mut buf)?;
            if sender.ip() == source && gate.request(&buf[..n], now) {
                reply = Some(sender);
            }
        }
        let next = gate.powered(now);
        if next != on {
            write(next)?;
            on = next;
        }
        if let Some(sender) = reply {
            let _ = cmd.send_to(gate.reply(on, now).as_bytes(), sender);
        }
    }
    write(false)
}

fn machine(name: &str, args: &Args) -> io::Result<()> {
    // Request LOW before binding. Reopening discards queued datagrams
    // and requires a new arm-off handshake.
    let line = Line::request(name, Mode::Output)?;
    let cmd = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, args.listen))?;
    let est = UdpSocket::bind((Ipv4Addr::LOCALHOST, args.estop_port))?;
    cmd.set_nonblocking(true)?;
    est.set_nonblocking(true)?;
    serve_machine(
        &cmd,
        &est,
        args.from.unwrap(),
        args.timeout,
        |on| line.write(on),
        running,
    )
}

fn presses(buf: &[u8]) -> impl Iterator<Item = &'static str> {
    const KEYS: [&str; 6] = ["up", "down", "reset", "dip", "fewer_dips", "enter"];
    buf.as_chunks::<{ size_of::<libc::input_event>() }>()
        .0
        .iter()
        .filter_map(|event| {
            let e = &event[event.len() - 8..];
            if u16::from_ne_bytes([e[0], e[1]]) != 1
                || i32::from_ne_bytes(e[4..].try_into().unwrap()) != 1
            {
                return None;
            }
            let key = u16::from_ne_bytes([e[2], e[3]]);
            KEYS.get(key.checked_sub(183)? as usize).copied()
        })
}

fn keys(out: &Outputs) -> io::Result<()> {
    let mut devices = Vec::<(PathBuf, fs::File)>::new();
    let mut due = Instant::now();
    let mut buf = [0; size_of::<libc::input_event>() * 64];
    while running() {
        if Instant::now() >= due {
            if let Ok(entries) = fs::read_dir("/dev/input/by-id") {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if entry
                        .file_name()
                        .as_encoded_bytes()
                        .ends_with(b"-event-kbd")
                        && !devices.iter().any(|(seen, _)| *seen == path)
                    {
                        match linux::open(&path, false) {
                            Ok(fd) => devices.push((path, fd)),
                            Err(e) => eprintln!("{}: {e}", path.display()),
                        }
                    }
                }
            }
            due = Instant::now() + D::from_secs(2);
        }
        let fds: Vec<_> = devices.iter().map(|(_, fd)| fd.as_raw_fd()).collect();
        let ready = poll(&fds, D::from_millis(500))?;
        for i in (0..devices.len()).rev().filter(|&i| ready[i]) {
            match devices[i].1.read(&mut buf) {
                Ok(n) if n > 0 => {
                    for key in presses(&buf[..n]) {
                        out.send(format!("TBK1 {key}\n").as_bytes());
                    }
                }
                _ => {
                    devices.swap_remove(i);
                }
            }
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args = Args::parse();
    if let Some(command) = args.command {
        supply::main(command);
        return Ok(());
    }
    let out = Outputs::new(&args.dest, args.bind)?;
    let aux = Outputs::new(&args.probe_dest, args.bind)?;
    linux::setup(!args.keys)?;
    let mut seq = 0;
    while running() {
        let result = if let Some(ref name) = args.machine {
            machine(name, &args)
        } else if let Some(ref name) = args.gpio {
            gpio(name, &out, &mut seq)
        } else if let Some(ref name) = args.probe {
            probe(
                name,
                &out,
                &mut seq,
                !matches!(args.probe_touched, Some(Level::Low)),
            )
        } else if args.keys {
            keys(&out)
        } else {
            serial(
                args.device
                    .as_deref()
                    .unwrap_or(Path::new("/dev/tatbot-estop")),
                &out,
                &aux,
                matches!(args.probe_touched, Some(Level::High)),
            )
        };
        if let Err(e) = result
            && running()
        {
            eprintln!("tatbot-relay: {e}, reopening");
            sleep(D::from_millis(500));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    #[test]
    fn machine_answers_its_own_commands_and_stops_on_silence() {
        let local = || UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let (cmd, est, client) = (local(), local(), local());
        let (to, heartbeat) = (cmd.local_addr().unwrap(), est.local_addr().unwrap());
        client.set_read_timeout(Some(D::from_secs(2))).unwrap();
        let keep = AtomicBool::new(true);
        let mut state = Vec::new();
        std::thread::scope(|scope| {
            let keep = &keep;
            let (tx, rx) = std::sync::mpsc::channel();
            let state = &mut state;
            let worker = scope.spawn(move || {
                serve_machine(
                    &cmd,
                    &est,
                    Ipv4Addr::LOCALHOST,
                    D::from_millis(75),
                    |on| {
                        state.push(on);
                        tx.send(on).unwrap();
                        Ok(())
                    },
                    || keep.load(Ordering::Relaxed),
                )
            });
            let exchange = |s: &str| {
                client.send_to(s.as_bytes(), to).unwrap();
                let mut buf = [0; 128];
                let n = client.recv(&mut buf).unwrap();
                String::from_utf8_lossy(&buf[..n]).into_owned()
            };
            struct Stop<'a>(&'a AtomicBool);
            impl Drop for Stop<'_> {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Relaxed)
                }
            }
            let stop = Stop(keep);
            assert!(!rx.recv_timeout(D::from_secs(2)).unwrap());
            assert_eq!(exchange("MCH1 0 1\n"), "MCS1 0 1 0 2\n");
            client.send_to(b"EST1 0 1\n", heartbeat).unwrap();
            assert_eq!(exchange("MCH1 1 0\n"), "MCS1 1 0 0 1\n");
            assert_eq!(exchange("MCH1 2 1\n"), "MCS1 2 1 1 1\n");
            assert!(rx.recv_timeout(D::from_secs(2)).unwrap());
            assert!(!rx.recv_timeout(D::from_secs(2)).unwrap());
            drop(stop);
            worker.join().unwrap().unwrap();
        });
        assert_eq!(state, [false, true, false, false]);
    }
}
