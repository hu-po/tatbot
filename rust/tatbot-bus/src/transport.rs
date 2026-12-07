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
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Producer, Stamp};

    fn envelope<T>(schema: &str, payload: T) -> Envelope<T> {
        Envelope {
            schema: schema.into(),
            producer: Producer {
                node: "mock".into(),
                pid: 0,
                sha: "test".into(),
                run_id: "test".into(),
            },
            stamp: Stamp {
                mono_ns: 0,
                wall_ns: 0,
                basis: "mock".into(),
            },
            seq: 1,
            payload,
        }
    }

    #[test]
    fn a_new_router_connection_cannot_complete_an_earlier_scan() {
        let (router_a, [endpoint_a]) = crate::tests::local_router(zenoh::Config::default());
        let (router_b, [endpoint_b]) = crate::tests::local_router(zenoh::Config::default());
        let bus = Bus::open_with(&[endpoint_a, endpoint_b], None).unwrap();
        let link = bus.watch_client_link().unwrap();
        let (original, replacement) =
            if bus.session.info().routers_zid().wait().next() == Some(router_a.zid()) {
                (router_a, router_b)
            } else {
                (router_b, router_a)
            };
        let key = "test/replacement";
        let seen = bus
            .session
            .liveliness()
            .declare_subscriber(key)
            .history(true)
            .wait()
            .unwrap();
        let _token = replacement.liveliness().declare_token(key).wait().unwrap();
        original.close().wait().unwrap();
        seen.recv_timeout(std::time::Duration::from_secs(5))
            .unwrap()
            .expect("client did not reach replacement");
        assert!(link.check().is_err());
        bus.watch_client_link().unwrap().check().unwrap();
    }

    #[test]
    fn zenoh_pubsub_roundtrip() {
        // Session-local transport test has no fleet endpoint and never discovers peers.
        let bus = Bus::open(&[]).unwrap();
        let subscriber = bus
            .session
            .declare_subscriber("tatbot/test/value")
            .wait()
            .unwrap();
        let msg = envelope("tatbot.test/1", 42u64);
        bus.publish("tatbot/test/value", &msg).unwrap();
        let sample = subscriber
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap()
            .unwrap();
        assert_eq!(
            decode::<u64>(&sample.payload().to_bytes(), "tatbot.test/1").unwrap(),
            msg
        );
        assert!(decode::<u64>(&sample.payload().to_bytes(), "tatbot.test/2").is_err());
    }
    #[test]
    fn decode_reports_schema_mismatch_before_payload_type_errors() {
        let msg = envelope("tatbot.test/2", serde_json::json!({"version": 2}));
        let bytes = serde_json::to_vec(&msg).unwrap();
        let err = decode::<u64>(&bytes, "tatbot.test/1").unwrap_err();
        assert_eq!(
            err.to_string(),
            "unknown schema tatbot.test/2; expected tatbot.test/1"
        );
    }
    #[test]
    fn credentials_are_the_first_user_password_line() {
        let c = Credentials::parse("\n tatbot : pa:ss \nother:x\n").unwrap();
        assert_eq!((c.user.as_str(), c.password.as_str()), ("tatbot", "pa:ss"));
        assert!(!format!("{c:?}").contains("pa:ss"));
        for text in [
            "",
            "# a comment, which zenohd refuses",
            "tatbot",
            "tatbot:",
            ":secret",
        ] {
            assert_eq!(Credentials::parse(text), None, "{text:?}");
        }
    }
    #[test]
    fn credentials_path_ignores_empty_home_and_empty_override() {
        use std::ffi::OsStr;
        assert_eq!(
            Credentials::resolve_path(Some(OsStr::new("")), Some(OsStr::new("/tmp/test-home"))),
            None
        );
        assert_eq!(Credentials::resolve_path(None, Some(OsStr::new(""))), None);
        assert_eq!(Credentials::resolve_path(None, None), None);
        assert_eq!(
            Credentials::resolve_path(None, Some(OsStr::new("/tmp/test-home"))),
            Some(std::path::PathBuf::from(
                "/tmp/test-home/.config/tatbot/bus-credentials"
            ))
        );
        assert_eq!(
            Credentials::resolve_path(
                Some(OsStr::new("/etc/tatbot/creds")),
                Some(OsStr::new("/tmp/test-home"))
            ),
            Some(std::path::PathBuf::from("/etc/tatbot/creds"))
        );
    }
    #[test]
    fn credentials_load_path_checks_existence_mode_and_syntax() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!(
            "tatbot-bus-creds-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bus-credentials");
        assert_eq!(Credentials::load_path(&path).unwrap(), None);
        std::fs::write(&path, "tatbot:secret\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
        assert!(
            Credentials::load_path(&path)
                .unwrap_err()
                .to_string()
                .contains("chmod 600")
        );
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            Credentials::load_path(&path).unwrap(),
            Some(Credentials {
                user: "tatbot".into(),
                password: "secret".into(),
            })
        );
        std::fs::write(&path, "# comment only\n").unwrap();
        assert!(
            Credentials::load_path(&path)
                .unwrap_err()
                .to_string()
                .contains("no user:password line")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    fn a_router_with_the_fleet_dictionary_admits_only_its_credential() {
        let dir = std::env::temp_dir().join(format!("tatbot-bus-auth-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dictionary = dir.join("bus-credentials");
        std::fs::write(&dictionary, "tatbot:fleet-secret\n").unwrap();
        let mut config = zenoh::Config::default();
        config
            .insert_json5(
                "transport/auth/usrpwd/dictionary_file",
                &serde_json::to_string(&dictionary).unwrap(),
            )
            .unwrap();
        let (_router, connect) = crate::tests::local_router(config);
        let fleet = Credentials::parse("tatbot:fleet-secret").unwrap();
        let wrong = Credentials::parse("tatbot:guess").unwrap();
        assert!(Bus::open_with(&connect, Some(&fleet)).is_ok());
        assert!(Bus::open_with(&connect, None).is_err());
        assert!(Bus::open_with(&connect, Some(&wrong)).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
