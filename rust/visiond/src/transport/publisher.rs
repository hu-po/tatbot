use std::{
    fs,
    io::{self, Write},
    os::{
        fd::AsRawFd,
        unix::{
            fs::FileTypeExt,
            net::{UnixListener, UnixStream},
        },
    },
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow};
use serde::Serialize;

use super::frame_set_parts;
use crate::{SynchronizedFrameSet, ownership::CameraLease};

// Bound how long a frame can wait for *any* subscriber, even if there are
// several slow readers or a reader makes progress a few bytes at a time.
const WRITE_WINDOW: Duration = Duration::from_millis(20);

fn unix_ns() -> i128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as i128
}

#[derive(Debug, Default, Serialize)]
pub struct UnixFrameSinkStats {
    pub clients: usize,
    pub clients_disconnected: u64,
    pub sets_replaced: u64,
    pub deliveries: u64,
    pub max_capture_to_write_ms: Option<f64>,
}

#[derive(Debug)]
pub struct UnixFramePublisher {
    _lease: CameraLease,
    listener: UnixListener,
    path: PathBuf,
    clients: Vec<UnixStream>,
    stats: UnixFrameSinkStats,
}

impl UnixFramePublisher {
    pub fn bind(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut lock_path = path.as_os_str().to_owned();
        lock_path.push(".lock");
        let lease = CameraLease::acquire(Path::new(&lock_path))?;
        if let Ok(metadata) = fs::symlink_metadata(&path) {
            if !metadata.file_type().is_socket() {
                anyhow::bail!(
                    "transport path {} exists and is not a socket",
                    path.display()
                );
            }
            // Only a refused connection is evidence that the old owner left.
            match UnixStream::connect(&path) {
                Ok(_) => anyhow::bail!(
                    "transport socket {} already has a live owner",
                    path.display()
                ),
                Err(error) if error.kind() == io::ErrorKind::ConnectionRefused => {}
                Err(error) => return Err(error).context("checking existing transport owner"),
            }
            fs::remove_file(&path)
                .with_context(|| format!("removing stale transport socket {}", path.display()))?;
        }
        let listener = UnixListener::bind(&path)
            .with_context(|| format!("binding transport socket {}", path.display()))?;
        let publisher = Self {
            _lease: lease,
            listener,
            path,
            clients: Vec::new(),
            stats: UnixFrameSinkStats::default(),
        };
        publisher
            .listener
            .set_nonblocking(true)
            .context("setting transport listener nonblocking")?;
        Ok(publisher)
    }

    pub fn poll_accept(&mut self) -> Result<usize> {
        let mut accepted = 0;
        loop {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    stream
                        .set_nonblocking(true)
                        .context("setting transport client nonblocking")?;
                    self.clients.push(stream);
                    accepted += 1;
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error).context("accepting transport client"),
            }
        }
        Ok(accepted)
    }

    /// Send a complete set to each ready reader. A reader with an unfinished
    /// packet at the deadline is disconnected to preserve stream framing.
    pub fn publish(&mut self, set: &SynchronizedFrameSet) -> Result<usize> {
        self.poll_accept()?;
        let (header, payloads) = frame_set_parts(set, None, Some(&unix_ns().to_string()))?;
        let parts: Vec<_> = std::iter::once(header.as_slice())
            .chain(payloads)
            .filter(|bytes| !bytes.is_empty())
            .collect();
        let capture_ns = match set.timestamp_basis.as_str() {
            "normalized_unix_ns" | "host_unix_ns" if set.timestamp_ns > 0 => Some(set.timestamp_ns),
            _ => None,
        };
        self.deliver(&parts, capture_ns, WRITE_WINDOW)
    }

    fn deliver(
        &mut self,
        parts: &[&[u8]],
        capture_ns: Option<i128>,
        window: Duration,
    ) -> Result<usize> {
        let mut fds: Vec<_> = self
            .clients
            .iter()
            .map(|stream| libc::pollfd {
                fd: stream.as_raw_fd(),
                events: libc::POLLOUT,
                revents: libc::POLLOUT,
            })
            .collect();
        let mut writes = vec![FrameWrite::default(); fds.len()];
        let deadline = Instant::now() + window;
        let mut waiting = fds.len();
        let mut delivered = 0;
        while waiting > 0 {
            for ((fd, progress), stream) in fds.iter_mut().zip(&mut writes).zip(&mut self.clients) {
                if fd.fd < 0 || fd.revents == 0 {
                    continue;
                }
                if fd.revents & libc::POLLOUT != 0 {
                    match progress.write(stream, parts) {
                        Ok(false) => continue,
                        Ok(true) => {
                            delivered += 1;
                            if let Some(age) = capture_ns
                                .map(|stamp| unix_ns() - stamp)
                                .filter(|age| *age >= 0)
                            {
                                let age_ms = age as f64 / 1e6;
                                let max = self.stats.max_capture_to_write_ms.get_or_insert(age_ms);
                                *max = max.max(age_ms);
                            }
                        }
                        Err(_) => {} // The reader left or its socket failed.
                    }
                }
                fd.fd = -1;
                waiting -= 1;
            }
            if waiting == 0 || !poll_writable(&mut fds, deadline)? {
                break;
            }
        }
        let before = self.clients.len();
        let mut completed = writes.iter().map(|progress| progress.part == parts.len());
        self.clients.retain(|_| completed.next().unwrap());
        self.stats.clients_disconnected += (before - self.clients.len()) as u64;
        self.stats.deliveries += delivered as u64;
        self.stats.clients = self.clients.len();
        Ok(delivered)
    }

    /// Move encoding and socket fan-out off the capture loop.
    pub fn into_sink(self) -> Result<UnixFrameSink> {
        let mailbox = Arc::new((Mutex::new(PendingFrame::default()), Condvar::new()));
        let inbox = mailbox.clone();
        let worker = thread::Builder::new()
            .name("vision-frame-socket".into())
            .spawn(move || self.publish_pending(&inbox))
            .context("starting frame socket worker")?;
        Ok(UnixFrameSink {
            mailbox,
            worker: Some(worker),
        })
    }

    fn publish_pending(
        mut self,
        inbox: &(Mutex<PendingFrame>, Condvar),
    ) -> Result<UnixFrameSinkStats> {
        let (state, ready) = inbox;
        loop {
            let mut pending = ready
                .wait_while(state.lock().unwrap(), |pending| {
                    pending.frame.is_none() && !pending.closed
                })
                .unwrap();
            let Some(frame) = pending.frame.take() else {
                self.stats.sets_replaced = pending.replaced;
                return Ok(std::mem::take(&mut self.stats));
            };
            drop(pending);
            self.publish(&frame)?;
        }
    }
}

impl Drop for UnixFramePublisher {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn poll_writable(fds: &mut [libc::pollfd], deadline: Instant) -> io::Result<bool> {
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(false);
        }
        let timeout = remaining.as_millis().max(1) as libc::c_int;
        // SAFETY: poll borrows the initialized slice only for this call.
        let ready = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, timeout) };
        if ready >= 0 {
            return Ok(ready > 0);
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

#[derive(Clone, Default)]
struct FrameWrite {
    part: usize,
    offset: usize,
}

impl FrameWrite {
    fn write(&mut self, stream: &mut UnixStream, parts: &[&[u8]]) -> io::Result<bool> {
        while let Some(bytes) = parts.get(self.part) {
            match stream.write(&bytes[self.offset..]) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(size) => {
                    self.offset += size;
                    if self.offset == bytes.len() {
                        self.part += 1;
                        self.offset = 0;
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(false),
                Err(error) => return Err(error),
            }
        }
        Ok(true)
    }
}

#[derive(Default)]
struct PendingFrame {
    frame: Option<Arc<SynchronizedFrameSet>>,
    replaced: u64,
    closed: bool,
}

pub struct UnixFrameSink {
    mailbox: Arc<(Mutex<PendingFrame>, Condvar)>,
    worker: Option<JoinHandle<Result<UnixFrameSinkStats>>>,
}

impl UnixFrameSink {
    pub fn submit(&mut self, frame: Arc<SynchronizedFrameSet>) -> Result<()> {
        if self
            .worker
            .as_ref()
            .is_some_and(|worker| worker.is_finished())
        {
            self.join()?;
            anyhow::bail!("frame socket worker stopped");
        }
        let (state, ready) = &*self.mailbox;
        let mut pending = state.lock().unwrap();
        let replaced = pending.frame.replace(frame);
        pending.replaced += u64::from(replaced.is_some());
        drop(pending);
        ready.notify_one();
        drop(replaced); // Free a superseded frame outside the lock.
        Ok(())
    }

    pub fn finish(mut self) -> Result<UnixFrameSinkStats> {
        self.close();
        self.join()
    }

    fn close(&self) {
        let (state, ready) = &*self.mailbox;
        state.lock().unwrap().closed = true;
        ready.notify_one();
    }

    fn join(&mut self) -> Result<UnixFrameSinkStats> {
        self.worker
            .take()
            .context("frame socket worker stopped")?
            .join()
            .map_err(|_| anyhow!("frame socket worker panicked"))?
    }
}

impl Drop for UnixFrameSink {
    fn drop(&mut self) {
        if self.worker.is_some() {
            self.close();
            let _ = self.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, io::Read, sync::mpsc};

    use super::super::UnixFrameClient;
    use super::*;

    #[test]
    fn a_blocked_first_reader_does_not_delay_the_next_reader() {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("frames.sock");
        let mut publisher = UnixFramePublisher::bind(&socket).unwrap();
        let stalled = UnixStream::connect(&socket).unwrap();
        assert_eq!(publisher.poll_accept().unwrap(), 1);
        let mut healthy = UnixStream::connect(&socket).unwrap();
        healthy
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        assert_eq!(publisher.poll_accept().unwrap(), 1);

        let payload = vec![0x3a; 1024 * 1024];
        let expected = payload.clone();
        let worker = thread::spawn(move || {
            let count = publisher
                .deliver(&[&payload], Some(unix_ns()), Duration::from_secs(4))
                .unwrap();
            assert_eq!(count, 1);
            publisher.stats.clients_disconnected
        });
        let mut received = vec![0; expected.len()];
        healthy.read_exact(&mut received).unwrap();
        // The stalled peer has never read. Keep it connected until the healthy
        // peer has the entire payload, then let the worker observe its close.
        drop(stalled);
        assert_eq!(received, expected);
        assert_eq!(worker.join().unwrap(), 1);
    }

    #[test]
    fn the_pending_slot_keeps_the_latest_set_and_flushes_it_on_close() {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("frames.sock");
        let publisher = UnixFramePublisher::bind(&socket).unwrap();
        let mut reader = UnixFrameClient::connect(&socket).unwrap();
        reader.set_read_timeout(Duration::from_secs(2)).unwrap();
        let mailbox = Arc::new((Mutex::new(PendingFrame::default()), Condvar::new()));
        let inbox = mailbox.clone();
        let (release, start) = mpsc::channel();
        let worker = thread::spawn(move || {
            start.recv().unwrap();
            publisher.publish_pending(&inbox)
        });
        let mut sink = UnixFrameSink {
            mailbox,
            worker: Some(worker),
        };
        for sequence in 1..=3 {
            sink.submit(Arc::new(SynchronizedFrameSet {
                sequence,
                timestamp_basis: "normalized_unix_ns".into(),
                timestamp_ns: unix_ns(),
                maximum_skew_ns: 0,
                frames: BTreeMap::new(),
            }))
            .unwrap();
        }
        release.send(()).unwrap();
        let stats = sink.finish().unwrap();
        assert_eq!(reader.recv().unwrap().sequence, 3);
        assert_eq!(stats.sets_replaced, 2);
        assert_eq!(stats.deliveries, 1);
        assert!(stats.max_capture_to_write_ms.is_some());
        assert!(!socket.exists());
    }
}
