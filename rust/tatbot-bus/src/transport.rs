//! TCP-only Zenoh transport with explicit endpoints and multicast scouting disabled.
use crate::Envelope;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use zenoh::{
    Wait,
    handlers::{RingChannel, RingChannelHandler},
    pubsub::Subscriber,
    sample::{Locality, Sample},
};
pub struct Bus {
    pub session: zenoh::Session,
}

/// Tracks the single TCP link of an explicitly connected client across a discovery scan.
pub struct ClientLink<'a> {
    session: &'a zenoh::Session,
    key: String,
    transport_changes: Subscriber<RingChannelHandler<Sample>>,
}

fn local_link_key(session: &zenoh::Session, selector: &str) -> zenoh::Result<String> {
    let replies = session
        .get(selector)
        .allowed_destination(Locality::SessionLocal)
        .wait()?;
    let reply = replies
        .into_iter()
        .next()
        .ok_or("bus client link is down")?;
    let sample = reply
        .into_result()
        .map_err(|e| format!("bus client link query: {e}"))?;
    Ok(sample.key_expr().to_string())
}

impl ClientLink<'_> {
    pub fn check(self) -> zenoh::Result<()> {
        // During teardown Zenoh removes the link before finalizing outstanding
        // queries. The transport ID can still be listed when their streams end.
        local_link_key(self.session, &self.key)?;
        if self.transport_changes.try_recv()?.is_some() {
            return Err("bus client transport changed during discovery".into());
        }
        Ok(())
    }
}

/// The fleet bus credential: the `user:password` line of the file
/// `$TATBOT_BUS_CREDENTIALS` names, else `~/.config/tatbot/bus-credentials`.
/// A missing file or an empty variable selects an anonymous client connection.
/// A router configured with the fleet credential refuses anonymous clients.
#[derive(Clone, PartialEq, Eq)]
pub struct Credentials {
    pub user: String,
    pub password: String,
}
impl std::fmt::Debug for Credentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Credentials {{ user: {:?}, password: <redacted> }}",
            self.user
        )
    }
}
impl Credentials {
    fn resolve_path(
        env_path: Option<&std::ffi::OsStr>,
        home: Option<&std::ffi::OsStr>,
    ) -> Option<std::path::PathBuf> {
        match env_path {
            Some(path) if path.is_empty() => None,
            Some(path) => Some(std::path::PathBuf::from(path)),
            None => match home {
                Some(home) if !home.is_empty() => {
                    Some(std::path::Path::new(home).join(".config/tatbot/bus-credentials"))
                }
                _ => None,
            },
        }
    }

    fn load_path(path: &std::path::Path) -> zenoh::Result<Option<Self>> {
        use std::io::Read;
        use std::os::unix::fs::PermissionsExt;
        let mut file = match std::fs::File::open(path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display()).into()),
        };
        let metadata = file
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if !metadata.is_dir() && metadata.permissions().mode() & 0o077 != 0 {
            return Err(format!("{} is readable by others: chmod 600 it", path.display()).into());
        }
        let mut text = String::new();
        file.read_to_string(&mut text)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&text)
            .map(Some)
            .ok_or_else(|| format!("{}: no user:password line", path.display()).into())
    }

    pub fn load() -> zenoh::Result<Option<Self>> {
        let env_path = std::env::var_os("TATBOT_BUS_CREDENTIALS");
        let home = std::env::var_os("HOME");
        let Some(path) = Self::resolve_path(env_path.as_deref(), home.as_deref()) else {
            return Ok(None);
        };
        Self::load_path(&path)
    }
    /// Read the first nonblank line as `user:password`. Split at the first colon,
    /// trim both fields and require both to be nonempty.
    pub fn parse(text: &str) -> Option<Self> {
        let line = text.lines().map(str::trim).find(|l| !l.is_empty())?;
        let (user, password) = line.split_once(':')?;
        let (user, password) = (user.trim(), password.trim());
        (!user.is_empty() && !password.is_empty()).then(|| Self {
            user: user.into(),
            password: password.into(),
        })
    }
}
impl Bus {
    /// A session on the fleet bus: a client of `connect` (the router), or with no
    /// endpoint a peer that nothing else reaches, so a test talks to itself. It
    /// never listens: the router is the only listener the fleet runs. A client
    /// presents this node's fleet credential when it holds one.
    pub fn open(connect: &[String]) -> zenoh::Result<Self> {
        let credentials = if connect.is_empty() {
            None
        } else {
            Credentials::load()?
        };
        Self::open_with(connect, credentials.as_ref())
    }
    /// Open a session with the supplied credential, bypassing credential file lookup.
    /// Pass `None` to connect anonymously.
    pub fn open_with(connect: &[String], credentials: Option<&Credentials>) -> zenoh::Result<Self> {
        let mut config = zenoh::Config::default();
        // Fleet services attach to the explicit router. Peer mode depends on
        // peer discovery/routing that the fleet deliberately disables.
        if !connect.is_empty() {
            config.insert_json5("mode", "\"client\"")?;
        }
        config.insert_json5("scouting/multicast/enabled", "false")?;
        config.insert_json5("connect/timeout_ms", "2000")?;
        config.insert_json5("connect/exit_on_failure", "true")?;
        config.insert_json5("connect/endpoints", &serde_json::to_string(connect)?)?;
        config.insert_json5("listen/endpoints", "[]")?;
        if let Some(c) = credentials {
            config.insert_json5(
                "transport/auth/usrpwd/user",
                &serde_json::to_string(&c.user)?,
            )?;
            config.insert_json5(
                "transport/auth/usrpwd/password",
                &serde_json::to_string(&c.password)?,
            )?;
        }
        Ok(Self {
            session: zenoh::open(config).wait()?,
        })
    }
    pub fn watch_client_link(&self) -> zenoh::Result<ClientLink<'_>> {
        let transports = format!("@/{}/session/transport/unicast/*", self.session.zid());
        // A reconnect can reuse the router ID and socket addresses.
        let transport_changes = self
            .session
            .declare_subscriber(&transports)
            .allowed_origin(Locality::SessionLocal)
            .with(RingChannel::new(1))
            .wait()?;
        let key = local_link_key(&self.session, &format!("{transports}/link/*"))?;
        Ok(ClientLink {
            session: &self.session,
            key,
            transport_changes,
        })
    }

    pub fn publish<T: Serialize>(&self, key: &str, value: &Envelope<T>) -> zenoh::Result<()> {
        self.session.put(key, serde_json::to_vec(value)?).wait()
    }
}
#[derive(Deserialize)]
struct EnvelopeHeader {
    schema: String,
}

/// The newest payload of every key a subscription matches, kept while this
/// value lives: a reader that wants the present state, not every sample.
pub struct Latest {
    slots: std::sync::Arc<std::sync::Mutex<std::collections::BTreeMap<String, Vec<u8>>>>,
    _subscriber: Box<dyn std::any::Any>,
}

impl Latest {
    /// Each key's newest payload so far, by key.
    pub fn snapshot(&self) -> std::collections::BTreeMap<String, Vec<u8>> {
        self.slots
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }
}

impl Bus {
    /// Follow `key_expr`, keeping only the newest payload of each key.
    pub fn latest(&self, key_expr: &str) -> zenoh::Result<Latest> {
        use zenoh::Wait;
        let slots: std::sync::Arc<std::sync::Mutex<std::collections::BTreeMap<String, Vec<u8>>>> =
            Default::default();
        let incoming = slots.clone();
        let subscriber = self
            .session
            .declare_subscriber(key_expr.to_owned())
            .callback(move |sample| {
                incoming
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .insert(
                        sample.key_expr().as_str().to_owned(),
                        sample.payload().to_bytes().to_vec(),
                    );
            })
            .wait()?;
        Ok(Latest {
            slots,
            _subscriber: Box::new(subscriber),
        })
    }
}

/// Check the wire schema before decoding the payload as `T`.
pub fn decode<T: DeserializeOwned>(bytes: &[u8], expected: &str) -> zenoh::Result<Envelope<T>> {
    decode_any(bytes, &[expected])
}

/// Read one of a subscriber's supported wire versions after checking the header.
pub fn decode_any<T: DeserializeOwned>(
    bytes: &[u8],
    expected: &[&str],
) -> zenoh::Result<Envelope<T>> {
    let header: EnvelopeHeader = serde_json::from_slice(bytes)?;
    if !expected.contains(&header.schema.as_str()) {
        return Err(format!(
            "unknown schema {}; expected {}",
            header.schema,
            expected.join(" or ")
        )
        .into());
    }
    serde_json::from_slice(bytes).map_err(Into::into)
}
