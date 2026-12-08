# Rust workspace

One Cargo workspace (`rust/Cargo.toml`). Every crate builds and tests with
fixtures, without access to the Tatbot deployment.

| Crate | What it is |
|---|---|
| `visiond` | camera ingestion: the wrist D405s and the overhead D555 (feature `realsense`), timestamped recording, synchronization, AprilTag detection (`fiducials`), the frame socket, bus publication and cockpit subscription (`zenoh`), and Rerun replay (`rerun`) |
| `tatbot-bus` | the versioned bus envelope and its Zenoh transport. Role lookup returns the first matching node in `config/nodes.json` order, using its nonempty hostname or its node name. |
| `trackd` | the wrist-cube tracker (`trackd`), body observer (`posed`), head-pose observer (`headd`), and overhead constellation observer (`constellationd`) all read from a camera owner's frame socket |
| `fleetctl` | service presence on the bus: `advertise` while a unit runs, `services` to list and check them |

## Build and test

`tatbot-bus` embeds `config/nodes.json` at build time. A checkout without that
entry uses `config/examples/nodes.json`. If the deployment map is a symlink,
its target must exist and be a regular file. Replacing either a regular map
or an existing link with a symlink selects its target on the next incremental
build, even when the target predates the previous build.

```bash
cd rust
cargo test
cargo test -p tatbot-bus --features zenoh  # includes loopback router authentication and service discovery
cargo test -p fleetctl --test services    # CLI checks against a local test router
cargo build --release -p tatbot-visiond --features rerun
```

`scripts/check rust` builds the workspace once with every feature this node
has and runs every crate's tests; `rust/check-profiles.json` names the
feature sets the deployed binaries are built with.

The Rerun SDK and recording codecs match the fleet viewer at 0.36.0.
The lock pins `parquet` and its six Arrow dependencies to 58.4.2. This
includes the `arrow-data` validation fix and the fix for plaintext bloom
filters in encrypted Parquet files (RUSTSEC-2026-0595).

Optional capture backends should be selected explicitly. A frame record must
carry device identity, requested and active profile, timestamp domain, sequence,
calibration revision, and health flags.

## Replay boundary

Replay and synchronization checks validate data handling, not geometry or safe
robot behavior. Keep live endpoints, credentials, calibration snapshots, and
deployment runbooks in the private engineering tree.
