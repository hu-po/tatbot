//! Versioned bus envelope, its Zenoh transport and fleet roles.
//! This bus is never part of the e-stop control path.
pub mod fleet;
#[cfg(feature = "zenoh")]
pub mod service;
#[cfg(feature = "zenoh")]
pub mod transport;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Envelope<T> {
    pub schema: String,
    pub producer: Producer,
    pub stamp: Stamp,
    pub seq: u64,
    pub payload: T,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Producer {
    pub node: String,
    pub pid: u32,
    pub sha: String,
    pub run_id: String,
}
impl Producer {
    fn from_env_values(
        node: impl Into<String>,
        program: &str,
        pid: u32,
        source_commit: Option<&str>,
        run_id: Option<&str>,
    ) -> Self {
        Self {
            node: node.into(),
            pid,
            sha: source_commit
                .filter(|value| !value.is_empty())
                .unwrap_or("development")
                .to_owned(),
            run_id: run_id
                .filter(|value| !value.is_empty())
                .map_or_else(|| format!("{program}-{pid}"), str::to_owned),
        }
    }

    /// This process on `node`: the run id its launcher exported (TATBOT_RUN_ID,
    /// else `<program>-<pid>`) and the source commit its release was built from
    /// (TATBOT_SOURCE_COMMIT at build time, else "development").
    pub fn this_process(node: impl Into<String>, program: &str) -> Self {
        let pid = std::process::id();
        let run_id = std::env::var("TATBOT_RUN_ID").ok();
        Self::from_env_values(
            node,
            program,
            pid,
            option_env!("TATBOT_SOURCE_COMMIT"),
            run_id.as_deref(),
        )
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Stamp {
    pub mono_ns: u64,
    pub wall_ns: u64,
    pub basis: String,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Liveliness {
    pub sha: String,
    pub schemas: Vec<String>,
    pub pid: u32,
    pub started_unix_ms: u64,
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "zenoh")]
    pub(super) fn local_router(mut config: zenoh::Config) -> (zenoh::Session, [String; 1]) {
        use zenoh::Wait;

        let socket = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoints = [format!("tcp/{}", socket.local_addr().unwrap())];
        config.insert_json5("mode", "\"router\"").unwrap();
        config
            .insert_json5("scouting/multicast/enabled", "false")
            .unwrap();
        config
            .insert_json5(
                "listen/endpoints",
                &serde_json::to_string(&endpoints).unwrap(),
            )
            .unwrap();
        drop(socket);
        (zenoh::open(config).wait().unwrap(), endpoints)
    }

    #[test]
    fn empty_source_commit_and_run_id_fall_back_to_defaults() {
        let fallback = Producer::from_env_values("test", "trackd", 42, Some(""), Some(""));
        assert_eq!(fallback.sha, "development");
        assert_eq!(fallback.run_id, "trackd-42");

        let explicit =
            Producer::from_env_values("test", "trackd", 42, Some("abc1234"), Some("run-1"));
        assert_eq!(explicit.sha, "abc1234");
        assert_eq!(explicit.run_id, "run-1");
    }
}
