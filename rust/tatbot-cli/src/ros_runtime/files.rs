//! Read the owner's records through the deployed overlay. Only plain shell
//! and coreutils are required on that node. Parse and validate here. The
//! caller supplies a static list of paths, never arguments from a command.
use super::{Result, Runner, Target, owner::bad, transport::tail};
use crate::{EXIT_HW_UNREACHABLE, EXIT_USAGE, nodes::shell_quote};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, fs, path::Path, time::Duration};

const DEFAULT_TIMEOUT_S: f64 = 30.0;
const MAX_TIMEOUT_S: f64 = 300.0;
const ENV_TEMPLATE_REL: &str = "ros/tatbot_bringup/scripts/env.sh.in";
// Exact SHA-256 of the reviewed canonical `ros/tatbot_bringup/scripts/env.sh.in`
// template (which unambiguously sets `export TATBOT_REPO="@ROOT@/repo"` after
// ROS setup sourcing, with numeric `@DOMAIN@` and `@PORT@`). Any drifted,
// custom, or missing template falls back to `source {root}/env.sh`.
const CANONICAL_ENV_TEMPLATE_SHA256: &str =
    "49c98bcdb0c6949fc022747be079d5a11dd0d57008e044589c8be37421772bdc";

/// Compute the normalized SHA-256 digest of a known `deploy`-generated `env.sh`
/// for `t`, requiring `repo/ros/tatbot_bringup/scripts/env.sh.in` to match the
/// exact reviewed canonical template digest.
pub(super) fn generated_env_digest(repo: &Path, t: &Target) -> Option<String> {
    let root_q = t.root_in_quotes();
    if root_q.contains("@DOMAIN@")
        || root_q.contains("@PORT@")
        || root_q.contains(['\0', '\r', '\n'])
    {
        return None;
    }
    let raw = fs::read(repo.join(ENV_TEMPLATE_REL)).ok()?;
    if format!("{:x}", Sha256::digest(&raw)) != CANONICAL_ENV_TEMPLATE_SHA256 {
        return None;
    }
    let template = std::str::from_utf8(&raw).ok()?;
    let normalized = template.replace("@ROOT@", &root_q);
    Some(format!("{:x}", Sha256::digest(normalized.as_bytes())))
}

/// Resolve `TATBOT_REPO` for owner-record operations without sourcing ROS
/// `setup.bash` when `{root}/env.sh` matches the exact generated template digest
/// for `t`. Missing, custom, symlinked, legacy, or malformed workspaces fall
/// back verbatim to `source "$_env"`.
pub(super) fn enter_env(repo: &Path, t: &Target, body: &str) -> String {
    let Some(expected_sha) = generated_env_digest(repo, t) else {
        return t.in_env(&format!("{{ {body}\n}}"));
    };
    let root_q = t.root_in_quotes();
    format!(
        concat!(
            r#"{{ _env="{root_q}/env.sh"; "#,
            r#"if [ ! -L "$_env" ] && [ -f "$_env" ] && [ -r "$_env" ] "#,
            r#"&& grep -Eq '^export ROS_DOMAIN_ID=[0-9]+$' -- "$_env" "#,
            r#"&& grep -Eq '^export TATBOT_ROS_ROUTER="tcp/127\.0\.0\.1:[0-9]+"$' -- "$_env" "#,
            r#"&& [ "$(sed -E -e 's/^(export ROS_DOMAIN_ID=)[0-9]+$/\1@DOMAIN@/' "#,
            r#"-e 's/^(export TATBOT_ROS_ROUTER="tcp\/127\.0\.0\.1:)[0-9]+(")$/\1@PORT@\2/' -- "$_env" "#,
            r#"| sha256sum | cut -d' ' -f1)" = "{expected_sha}" ]; then "#,
            r#"export TATBOT_REPO="{root_q}/repo"; "#,
            r#"else source "$_env"; fi; }} && {{ {body}"#,
            "\n}}"
        ),
        root_q = root_q,
        expected_sha = expected_sha,
        body = body,
    )
}

fn owner_timeout() -> Result<Duration> {
    let Some(raw) = env::var("TATBOT_OWNER_READ_TIMEOUT_S")
        .ok()
        .filter(|s| !s.trim().is_empty())
    else {
        return Ok(Duration::from_secs_f64(DEFAULT_TIMEOUT_S));
    };
    let secs = raw
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= MAX_TIMEOUT_S)
        .ok_or_else(|| {
            (
                EXIT_USAGE,
                format!(
                    "TATBOT_OWNER_READ_TIMEOUT_S='{raw}': expected a finite timeout in (0, {MAX_TIMEOUT_S}] s"
                ),
            )
        })?;
    Ok(Duration::from_secs_f64(secs))
}

pub(super) struct Files {
    pub utc: String,
    pub repo_dir: String,
    rows: BTreeMap<String, String>,
}

impl Files {
    pub fn fetch(
        r: &mut Runner,
        t: &Target,
        label: &str,
        names: &'static str,
    ) -> Result<Option<Self>> {
        Self::fetch_with(r, t, label, names, "")
    }

    pub fn fetch_with(
        r: &mut Runner,
        t: &Target,
        label: &str,
        names: &'static str,
        extra: &'static str,
    ) -> Result<Option<Self>> {
        let script = format!(
            r#"set -e
cd "${{TATBOT_REPO:?}}"
printf '\0tatbot.records/1\0%s\0%s\0' "$(date -u +%FT%TZ)" "$(pwd -P)"
for path in {names}; do
  if [ -f "$path" ]; then
    printf '%s\0' "$path"
    cat -- "$path"
    printf '\0'
  elif [ -e "$path" ] || [ -L "$path" ]; then
    echo "not a regular record: $path" >&2
    exit 1
  fi
done
{extra}printf 'END\0'"#
        );
        let argv = t.shell(&enter_env(&r.ctx.repo, t, &script), false);
        if r.ctx.dry_run {
            r.announce(label, &argv);
            return Ok(None);
        }
        let limit = owner_timeout()?;
        let reply = r.capture_within(&argv, None, limit).map_err(|(code, msg)| {
            if code == EXIT_HW_UNREACHABLE {
                (code, format!("no answer from {}: {msg}", t.node))
            } else {
                (code, msg)
            }
        })?;
        checked(t, &reply)?;
        let data = std::str::from_utf8(&reply.stdout).map_err(bad)?;
        let (_, body) = data
            .split_once("\0tatbot.records/1\0")
            .ok_or_else(|| bad(format!("no {label} records from {}", t.node)))?;
        let mut fields = body.split_terminator('\0');
        let mut next = || fields.next().ok_or_else(|| bad("incomplete owner records"));
        let utc = next()?.to_owned();
        let repo_dir = next()?.to_owned();
        let mut rows = BTreeMap::new();
        loop {
            let key = next()?;
            if key == "END" {
                break;
            }
            let contents = next()?;
            if rows.insert(key.into(), contents.into()).is_some() {
                return Err(bad(format!("duplicate record {key}")));
            }
        }
        if fields.next().is_some() {
            return Err(bad("unexpected owner record data"));
        }
        Ok(Some(Self {
            utc,
            repo_dir,
            rows,
        }))
    }
    pub fn opt_read(&self, name: &str) -> Option<&str> {
        self.rows.get(name).map(String::as_str)
    }
    pub fn read(&self, name: &str) -> Result<&str> {
        self.opt_read(name)
            .ok_or_else(|| bad(format!("missing {name} on the ROS owner")))
    }
    pub fn record(&self, name: &str) -> Result<Option<Value>> {
        self.rows
            .get(name)
            .map(|text| serde_json::from_str(text).map_err(|e| bad(format!("{name}: {e}"))))
            .transpose()
    }
    pub fn opt_yaml(&self, name: &str) -> Result<Option<Value>> {
        self.rows
            .get(name)
            .map(|text| {
                crate::tools::parse_yaml(text)
                    .map(Value::Object)
                    .map_err(|e| bad(format!("{name}: {e}")))
            })
            .transpose()
    }
    pub fn yaml(&self, name: &str) -> Result<Value> {
        crate::tools::parse_yaml(self.read(name)?)
            .map(Value::Object)
            .map_err(|e| bad(format!("{name}: {e}")))
    }
    pub fn matching<'a>(&'a self, prefix: &str, suffix: &str) -> Vec<(&'a str, &'a str)> {
        self.rows
            .iter()
            .filter_map(|(k, v)| {
                let mid = k.strip_prefix(prefix)?.strip_suffix(suffix)?;
                Some((mid, v.as_str()))
            })
            .collect()
    }
    pub fn replace(
        &self,
        r: &Runner,
        t: &Target,
        path: &'static str,
        contents: &str,
    ) -> Result<()> {
        // Refuse to overwrite a concurrent edit. Stage beside the destination so
        // readers always see a complete document.
        let check = match self.rows.get(path) {
            Some(text) => format!(
                r#"test "$(sha256sum < "$file" | cut -d' ' -f1)" = {:x}"#,
                Sha256::digest(text.as_bytes())
            ),
            None => r#"[ ! -e "$file" ]"#.into(),
        };
        let script = format!(
            r#"set -e
cd "${{TATBOT_REPO:?}}"
[ "$(pwd -P)" = {repo_dir} ] || {{ echo "owner repo changed: $(pwd -P)" >&2; exit 1; }}
file={}
mkdir -p -- "$(dirname "$file")"
stage=$(mktemp "$file.XXXXXX")
trap 'rm -- "$stage"' EXIT
cat > "$stage"
if [ -e "$file" ]; then chmod --reference="$file" "$stage"; fi
{check} || {{ echo "record changed: $file" >&2; exit 1; }}
mv -f -- "$stage" "$file"
trap - EXIT"#,
            shell_quote(path),
            repo_dir = shell_quote(&self.repo_dir),
        );
        let argv = t.shell(&enter_env(&r.ctx.repo, t, &script), false);
        let limit = owner_timeout()?;
        let reply = r
            .capture_within(&argv, Some(contents.as_bytes()), limit)
            .map_err(|(code, msg)| {
                if code == EXIT_HW_UNREACHABLE {
                    (code, format!("no answer from {}: {msg}", t.node))
                } else {
                    (code, msg)
                }
            })?;
        checked(t, &reply)
    }
}

fn checked(t: &Target, reply: &std::process::Output) -> Result<()> {
    if reply.status.success() {
        return Ok(());
    }
    let code = if reply.status.code() == Some(255) {
        EXIT_HW_UNREACHABLE
    } else {
        1
    };
    Err((code, format!("{}: {}", t.node, tail(&reply.stderr))))
}
