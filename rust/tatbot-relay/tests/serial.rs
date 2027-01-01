use std::{
    fs::File,
    io::Write,
    net::{Ipv4Addr, UdpSocket},
    os::fd::{AsRawFd, FromRawFd},
    process::{Child, Command},
    time::Duration,
};

struct Relay(Child);
impl Drop for Relay {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn pico_bytes_are_routed_without_synthesizing_heartbeats() {
    let listener = || {
        let socket = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        socket
    };
    let (one, two, probe) = (listener(), listener(), listener());
    let mut master = -1;
    let mut slave = -1;
    // SAFETY: openpty initializes both descriptors. All optional pointers are null.
    let (mut pico, serial) = unsafe {
        assert_eq!(
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null()
            ),
            0
        );
        (File::from_raw_fd(master), File::from_raw_fd(slave))
    };
    let path = std::fs::read_link(format!("/proc/self/fd/{}", serial.as_raw_fd())).unwrap();
    let mut relay = Relay(
        Command::new(env!("CARGO_BIN_EXE_tatbot-relay"))
            .arg("--device")
            .arg(path)
            .arg("--dest")
            .arg(one.local_addr().unwrap().to_string())
            .arg("--dest")
            .arg(two.local_addr().unwrap().to_string())
            .arg("--probe-dest")
            .arg(probe.local_addr().unwrap().to_string())
            .args(["--probe-touched", "high"])
            .spawn()
            .unwrap(),
    );
    let mut buf = [0; 256];
    for _ in 0..30 {
        pico.write_all(b"EST1 1 0\n").unwrap();
        if one.recv(&mut buf).is_ok() {
            break;
        }
        assert!(relay.0.try_wait().unwrap().is_none());
    }
    let recv = |s: &UdpSocket| {
        let mut bytes = [0; 256];
        let n = s.recv(&mut bytes).unwrap();
        bytes[..n].to_vec()
    };
    assert_eq!(recv(&two), b"EST1 1 0\n");
    pico.write_all(b"PRB1 7 0\nEST1 2").unwrap();
    assert!(recv(&probe).starts_with(b"PRB1 7 1 0 "));
    assert!(one.recv(&mut buf).is_err());
    pico.write_all(b" 1\n").unwrap();
    for reader in [&one, &two] {
        assert_eq!(recv(reader), b"EST1 2 1\n");
    }
    pico.write_all(&[b'x'; 1024]).unwrap();
    pico.write_all(b"EST1 44 1\n").unwrap();
    assert!(one.recv(&mut buf).is_err());
}
