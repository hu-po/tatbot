//! Fleet roles, resolved from `config/nodes.json` at compile time (build.rs
//! falls back to `config/examples/nodes.json` where a checkout has none).
//! Role lookup visits nodes in file order and reads string entries from each
//! node's `roles` array. Nodes without a `roles` array are skipped.
//!
//! No crate names a node: a deployment describing a different fleet in its own
//! `config/nodes.json` gets its own answer without a patch.

use serde::de::{self, Deserialize, Deserializer, MapAccess, Visitor};
use std::fmt;
use std::sync::OnceLock;

const NODES_JSON: &str = include_str!(env!("TATBOT_NODES_JSON"));

struct NodeEntry {
    hostname: String,
    roles: Vec<String>,
}

impl NodeEntry {
    fn from_record(name: String, record: &serde_json::Value) -> Option<Self> {
        let roles = record
            .get("roles")?
            .as_array()?
            .iter()
            .filter_map(serde_json::Value::as_str)
            .map(str::to_owned)
            .collect();
        let hostname = record
            .get("hostname")
            .and_then(serde_json::Value::as_str)
            .filter(|hostname| !hostname.is_empty())
            .map_or(name, str::to_owned);
        Some(Self { hostname, roles })
    }
}

struct NodesMap(Vec<NodeEntry>);

impl<'de> Deserialize<'de> for NodesMap {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct NodesVisitor;

        impl<'de> Visitor<'de> for NodesVisitor {
            type Value = NodesMap;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object mapping node names to records")
            }

            fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut entries = Vec::new();
                while let Some(name) = map.next_key::<String>()? {
                    if name.starts_with("//") || name.starts_with("__") {
                        let _: de::IgnoredAny = map.next_value()?;
                        continue;
                    }
                    let record = map.next_value()?;
                    if let Some(entry) = NodeEntry::from_record(name, &record) {
                        entries.push(entry);
                    }
                }
                Ok(NodesMap(entries))
            }
        }

        deserializer.deserialize_map(NodesVisitor)
    }
}

fn parse_nodes(json: &str) -> Vec<NodeEntry> {
    serde_json::from_str::<NodesMap>(json)
        .map(|map| map.0)
        .unwrap_or_default()
}

fn node_with_role_in<'a>(nodes: &'a [NodeEntry], role: &str) -> Option<&'a str> {
    nodes
        .iter()
        .find(|entry| entry.roles.iter().any(|r| r == role))
        .map(|entry| entry.hostname.as_str())
}

/// The first node carrying `role` in `config/nodes.json` order — its `hostname`
/// alias where it has one. `None` when the map names no such node.
pub fn node_with_role(role: &str) -> Option<&'static str> {
    static NODES: OnceLock<Vec<NodeEntry>> = OnceLock::new();
    let nodes = NODES.get_or_init(|| parse_nodes(NODES_JSON));
    node_with_role_in(nodes, role)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_a_role_and_refuses_an_unknown_one() {
        assert!(node_with_role("ros").is_some());
        assert!(node_with_role("no-such-role").is_none());
    }

    #[test]
    fn preserves_document_order_and_ignores_empty_hostname() {
        let nodes = parse_nodes(
            r#"{
                "//": "comment",
                "__rig__": {"roles": ["sim"]},
                "zebra": {"roles": ["sim"], "hostname": ""},
                "alpha": {"roles": ["sim"], "hostname": "alpha-host"},
                "beta": {"roles": ["station"], "hostname": "beta-host"}
            }"#,
        );
        assert_eq!(node_with_role_in(&nodes, "sim"), Some("zebra"));
        assert_eq!(node_with_role_in(&nodes, "station"), Some("beta-host"));
        assert_eq!(node_with_role_in(&nodes, "missing"), None);
    }
}
