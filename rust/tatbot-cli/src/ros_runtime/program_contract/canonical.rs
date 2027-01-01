//! A program's JSON, read by serde_json into values that keep a whole number and a decimal apart, and its digest.
//! `tatbot_contracts.ros_program.program_sha256` is the same digest in Python; `tatbot_contracts.canonical.parse_json` there
//! also takes a decimal of 2^53 or more.

use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fmt;

const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonVal>),
    Object(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Strict Python `type(v) is int` (never matches booleans or floats).
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }

    /// Strict Python `type(v) in (int, float)` (never matches booleans).
    pub fn as_num(&self) -> Option<f64> {
        match self {
            Self::Int(n) => Some(*n as f64),
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_array_mut(&mut self) -> Option<&mut Vec<JsonVal>> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn obj_set(&mut self, key: &str, val: JsonVal) {
        if let Self::Object(pairs) = self {
            if let Some((_, existing)) = pairs.iter_mut().find(|(k, _)| k == key) {
                *existing = val;
            } else {
                pairs.push((key.to_owned(), val));
            }
        }
    }

    pub fn obj_remove(&mut self, key: &str) -> Option<JsonVal> {
        if let Self::Object(pairs) = self
            && let Some(idx) = pairs.iter().position(|(k, _)| k == key)
        {
            return Some(pairs.remove(idx).1);
        }
        None
    }

    pub fn as_object(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            Self::Object(pairs) => Some(pairs),
            _ => None,
        }
    }

    pub fn obj_get(&self, key: &str) -> Option<&JsonVal> {
        self.as_object()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn obj_contains(&self, key: &str) -> bool {
        self.obj_get(key).is_some()
    }

    pub fn is_truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(b) => *b,
            Self::Int(n) => *n != 0,
            Self::Float(f) => *f != 0.0,
            Self::Str(s) => !s.is_empty(),
            Self::Array(items) => !items.is_empty(),
            Self::Object(pairs) => !pairs.is_empty(),
        }
    }

    pub fn is_unhashable(&self) -> bool {
        matches!(self, Self::Array(_) | Self::Object(_))
    }

    /// Python value equality (`==`) across JSON values: `0 == 0.0 == False`,
    /// `1 == 1.0 == True`, arrays compare elementwise, objects ignore key order.
    pub fn py_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::Array(a), Self::Array(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.py_eq(y))
            }
            (Self::Object(a), Self::Object(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .all(|(k, v)| b.iter().find(|(bk, _)| bk == k).is_some_and(|(_, bv)| v.py_eq(bv)))
            }
            _ => match (self.py_number(), other.py_number()) {
                (Some(a), Some(b)) => a == b,
                _ => false,
            },
        }
    }

    fn py_number(&self) -> Option<f64> {
        match self {
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            Self::Int(n) => Some(*n as f64),
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }

    pub fn to_serde_value(&self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(b) => Value::Bool(*b),
            Self::Int(n) => Value::Number(Number::from(*n)),
            Self::Float(f) => Value::Number(
                Number::from_f64(*f).expect("validated JsonVal::Float must be finite"),
            ),
            Self::Str(s) => Value::String(s.clone()),
            Self::Array(items) => Value::Array(items.iter().map(Self::to_serde_value).collect()),
            Self::Object(pairs) => {
                let mut map = Map::with_capacity(pairs.len());
                for (k, v) in pairs {
                    map.insert(k.clone(), v.to_serde_value());
                }
                Value::Object(map)
            }
        }
    }
}

/// Refuses what two readers could take for different programs: a repeated key, -0, and a whole number that a 64-bit float
/// may have rounded. serde_json gives whole numbers past 64 bits as floats, so a whole float that large is refused too.
struct Strict;

impl<'de> Visitor<'de> for Strict {
    type Value = JsonVal;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_unit<E: Error>(self) -> Result<JsonVal, E> {
        Ok(JsonVal::Null)
    }

    fn visit_bool<E: Error>(self, v: bool) -> Result<JsonVal, E> {
        Ok(JsonVal::Bool(v))
    }

    fn visit_u64<E: Error>(self, v: u64) -> Result<JsonVal, E> {
        if v > MAX_SAFE_INTEGER {
            return Err(E::custom("a whole number of 2^53 or more is not exact everywhere"));
        }
        Ok(JsonVal::Int(v as i64))
    }

    fn visit_i64<E: Error>(self, v: i64) -> Result<JsonVal, E> {
        self.visit_u64::<E>(v.unsigned_abs())?;
        Ok(JsonVal::Int(v))
    }

    fn visit_f64<E: Error>(self, v: f64) -> Result<JsonVal, E> {
        if v == 0.0 && v.is_sign_negative() {
            return Err(E::custom("-0 is not canonical"));
        }
        if v.fract() == 0.0 {
            self.visit_u64::<E>(v.abs() as u64)?;
        }
        Ok(JsonVal::Float(v))
    }

    fn visit_str<E: Error>(self, v: &str) -> Result<JsonVal, E> {
        Ok(JsonVal::Str(v.to_owned()))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<JsonVal, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(JsonVal::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<JsonVal, A::Error> {
        let mut pairs: Vec<(String, JsonVal)> = Vec::new();
        let mut seen = HashSet::new();
        while let Some((key, value)) = map.next_entry::<String, JsonVal>()? {
            if !seen.insert(key.clone()) {
                return Err(A::Error::custom(format!("duplicate key {key:?}")));
            }
            pairs.push((key, value));
        }
        Ok(JsonVal::Object(pairs))
    }
}

impl<'de> Deserialize<'de> for JsonVal {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(Strict)
    }
}

pub fn parse_json(bytes: &[u8]) -> Result<JsonVal, serde_json::Error> {
    serde_json::from_slice(bytes)
}

/// Format a finite binary64 value matching Python's `repr(float)` / `json.dumps`.
pub fn py_repr_float(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    if value < 0.0 {
        return format!("-{}", py_repr_float(-value));
    }
    let sci = format!("{value:e}");
    let (mantissa, exp_str) = sci.split_once('e').expect("scientific float");
    let exp: i32 = exp_str.parse().expect("scientific exponent");
    if !(-4..16).contains(&exp) {
        let sign = if exp >= 0 { '+' } else { '-' };
        let mag = exp.unsigned_abs();
        return format!("{mantissa}e{sign}{mag:02}");
    }
    let digits: String = mantissa.chars().filter(|&c| c != '.').collect();
    if exp < 0 {
        format!("0.{}{digits}", "0".repeat((-exp - 1) as usize))
    } else {
        let point = (exp + 1) as usize;
        if point < digits.len() {
            format!("{}.{}", &digits[..point], &digits[point..])
        } else {
            format!("{digits}{}.0", "0".repeat(point - digits.len()))
        }
    }
}

fn write_py_json_str(out: &mut String, text: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let push_u16 = |out: &mut String, u: u16| {
        out.push_str("\\u");
        out.push(HEX[((u >> 12) & 0xf) as usize] as char);
        out.push(HEX[((u >> 8) & 0xf) as usize] as char);
        out.push(HEX[((u >> 4) & 0xf) as usize] as char);
        out.push(HEX[(u & 0xf) as usize] as char);
    };
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\x7f' => push_u16(out, c as u16),
            c if c.is_ascii() => out.push(c),
            c => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    push_u16(out, *u);
                }
            }
        }
    }
    out.push('"');
}

fn write_py_json_sorted(out: &mut String, value: &JsonVal) -> Result<(), String> {
    match value {
        JsonVal::Null => out.push_str("null"),
        JsonVal::Bool(true) => out.push_str("true"),
        JsonVal::Bool(false) => out.push_str("false"),
        JsonVal::Int(n) => out.push_str(&n.to_string()),
        JsonVal::Float(f) => {
            if !f.is_finite() {
                return Err("Out of range float values are not JSON compliant".into());
            }
            out.push_str(&py_repr_float(*f));
        }
        JsonVal::Str(s) => write_py_json_str(out, s),
        JsonVal::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json_sorted(out, item)?;
            }
            out.push(']');
        }
        JsonVal::Object(pairs) => {
            let mut ordered: Vec<&(String, JsonVal)> = pairs.iter().collect();
            ordered.sort_by(|(a, _), (b, _)| a.cmp(b));
            out.push('{');
            for (i, (k, v)) in ordered.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json_str(out, k);
                out.push_str(": ");
                write_py_json_sorted(out, v)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Match `tatbot_contracts.ros_program.program_sha256`:
/// `hashlib.sha256(json.dumps(program, sort_keys=True, allow_nan=False).encode()).hexdigest()`.
pub fn program_sha256(value: &JsonVal) -> Result<String, String> {
    let mut out = String::new();
    write_py_json_sorted(&mut out, value)?;
    Ok(hex::encode(Sha256::digest(out.as_bytes())))
}
