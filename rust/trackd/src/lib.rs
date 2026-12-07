//! Fleet trackers on the camera node. The wrist tracker (`trackd`) estimates
//! end-effector poses, while the stencil observer (`stencild`), body observer
//! (`posed`), head-pose observer (`headd`), and overhead constellation observer
//! (`constellationd`) each supervise a Python estimator. No camera backend or
//! arm driver lives here; every binary is a subscriber to an owner's socket.
pub mod capture;
pub mod evidence;
pub mod supervisor;
pub mod worker;

use anyhow::Result;
use std::{
    collections::VecDeque,
    path::Path,
    sync::{Arc, Mutex},
    time::Duration,
};
use tatbot_visiond::ReceivedFrameSet;

pub fn now_unix_ns() -> Result<i128> {
    Ok(std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos() as i128)
}

/// Append to a tracker's rolling window of the latest 100 metric samples.
pub fn record_sample(samples: &mut VecDeque<f64>, value: f64) {
    samples.push_back(value);
    if samples.len() > 100 {
        samples.pop_front();
    }
}

/// The 95th percentile of a metric window, 0 before its first sample.
pub fn p95(samples: &VecDeque<f64>) -> f64 {
    let mut sorted = samples.iter().copied().collect::<Vec<_>>();
    sorted.sort_by(f64::total_cmp);
    sorted
        .get(sorted.len().saturating_sub(1) * 95 / 100)
        .copied()
        .unwrap_or(0.0)
}

/// Connect to a camera owner's frame socket and read sets on a background
/// thread, reconnecting whenever the owner drops a lagging reader.
pub fn subscribe_socket(
    socket: &Path,
    mut on_set: impl FnMut(ReceivedFrameSet) + Send + 'static,
    mut on_reconnect: impl FnMut() -> u64 + Send + 'static,
) -> Result<Arc<Mutex<Option<String>>>> {
    // The capture owner is ordered first by the unit, and its `Type=notify`
    // unit reports ready only once bound; an owner started by hand or
    // restarted may still be binding, so absorb that gap here rather than
    // exiting and leaning on `Restart=`.
    let mut client =
        tatbot_visiond::UnixFrameClient::connect_within(socket, tatbot_visiond::CONNECT_WINDOW)?;
    client.set_read_timeout(Duration::from_secs(2))?;
    let reader_error = Arc::new(Mutex::new(None));
    let error = reader_error.clone();
    let path = socket.display().to_string();
    std::thread::spawn(move || {
        loop {
            match client.recv_if_ready() {
                Ok(None) => continue,
                Ok(Some(set)) => on_set(set),
                // The owner drops a reader that falls its write window behind
                // (busy host): connect again rather than exit.
                Err(e) if tatbot_visiond::UnixFrameClient::dropped(&e) => {
                    let total = on_reconnect();
                    eprintln!("camera owner socket {path}: {e}; connecting again ({total})");
                    if let Err(e) = client.reconnect() {
                        *error.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!("{e:#}"));
                        break;
                    }
                }
                Err(e) => {
                    *error.lock().unwrap_or_else(|e| e.into_inner()) = Some(e.to_string());
                    break;
                }
            }
        }
    });
    Ok(reader_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::Write,
        os::unix::net::UnixListener,
        sync::{
            atomic::{AtomicU64, Ordering},
            mpsc,
        },
    };
    use tatbot_visiond::{SynchronizedFrameSet, transport::encode_frame_set};

    #[test]
    fn subscriber_delivers_after_reconnect_and_latches_a_protocol_error() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("frames.sock");
        let owner = UnixListener::bind(&path).unwrap();
        let reconnects = Arc::new(AtomicU64::new(0));
        let count = reconnects.clone();
        let (delivered, received) = mpsc::channel();
        let error = subscribe_socket(
            &path,
            move |set| delivered.send(set.sequence).unwrap(),
            move || count.fetch_add(1, Ordering::Relaxed) + 1,
        )
        .unwrap();
        drop(owner.accept().unwrap());
        let server = std::thread::spawn(move || {
            let (mut second, _) = owner.accept().unwrap();
            let set = SynchronizedFrameSet {
                sequence: 42,
                timestamp_basis: "normalized_unix_ns".into(),
                timestamp_ns: 100,
                maximum_skew_ns: 0,
                frames: Default::default(),
            };
            second
                .write_all(&encode_frame_set(&set, None).unwrap())
                .unwrap();
            second.write_all(&0_u32.to_be_bytes()).unwrap();
        });

        let timeout = Duration::from_secs(5);
        assert_eq!(received.recv_timeout(timeout).unwrap(), 42);
        // Dropping the reader's delivery callback signals that the thread exited.
        assert_eq!(
            received.recv_timeout(timeout),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
        assert_eq!(
            error.lock().unwrap().as_deref(),
            Some("invalid frame-set header length 0")
        );
        assert_eq!(reconnects.load(Ordering::Relaxed), 1);
        server.join().unwrap();
    }
}
