//! What may be written of a frontend's message.
//!
//! A fragment that is dumped for a later look is written in its debug form with everything it
//! carries replaced, unless the rule below knows it to be part of the plan's shape. The rule
//! is closed: what it does not name is not written.
//!
//! - The shape stays: the names of fields and types, and where a list, a map or a structure
//!   begins and ends.
//! - A text stays only when it is a name of the plan — of a column, a table, a database, a
//!   function or a connector ([`NAMES`]).
//! - A number stays only under a field that holds an id, a kind, a count, a size or a position
//!   of the plan ([`NUMBERS`]). So a numeric literal, a byte of a token or of a dictionary,
//!   and any other number are not written. `NaN` and `inf` are numbers.
//! - A key of a map stays only when it is a number and the map is keyed by the ids of nodes,
//!   slots or drivers ([`KEYED`]).
//! - `None` and an empty list, map or structure stay.
//! - `true`, `false` and the name of a variant stay, except under a field that holds the value
//!   of a literal ([`PAYLOADS`]): the value of a literal is not written, whatever its type.
//! - A line that is not understood is replaced whole, and so is everything below it.

/// What stands for what is not written.
const REDACTED: &str = "<redacted>";

/// The fields whose text is a name of the plan.
const NAMES: [&str; 7] = [
    "col_name",
    "column_name",
    "connector_name",
    "db_name",
    "function_name",
    "name",
    "table_name",
];

/// The fields whose numbers are ids, kinds, counts, sizes or positions of the plan.
const NUMBERS: [&str; 38] = [
    "backend_num",
    "column_pos",
    "dest_node_id",
    "file_content",
    "file_format",
    "file_length",
    "fragment_instance_id",
    "hi",
    "id",
    "instances_number",
    "len",
    "length",
    "limit",
    "lo",
    "min_max_tuple_id",
    "node_id",
    "node_type",
    "nullable_tuples",
    "num_children",
    "offset",
    "opcode",
    "parent",
    "partition_id",
    "pipeline_dop",
    "precision",
    "protocol_version",
    "query_id",
    "row_tuples",
    "scale",
    "sender_id",
    "slot_id",
    "slot_idx",
    "table_id",
    "table_type",
    "tuple_id",
    "type_",
    "types",
    "vslot_ref",
];

/// The fields that hold the value of a literal of an expression.
const PAYLOADS: [&str; 1] = ["value"];

/// The maps whose keys are ids of nodes, slots or drivers.
const KEYED: [&str; 5] = [
    "common_slot_map",
    "node_to_per_driver_seq_scan_ranges",
    "per_exch_num_senders",
    "per_node_scan_ranges",
    "slot_map",
];

/// The pretty debug form `text` (`{:#?}`) with everything replaced that the rule of this
/// module does not keep.
pub(crate) fn redact_debug(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    // The containers that are open above the current line: their indentation, the field they
    // are the value of ("" when they are not the value of a field), and whether the line that
    // opened them was understood.
    let mut open: Vec<(usize, &str, bool)> = Vec::new();
    for line in text.lines() {
        let body = line.trim_start_matches(' ');
        let indent = line.len() - body.len();
        while open.last().is_some_and(|(at, _, _)| *at >= indent) {
            open.pop();
        }
        let below_unknown = open.iter().any(|(_, _, understood)| !understood);
        let owner = open
            .iter()
            .rev()
            .map(|(_, name, _)| *name)
            .find(|name| !name.is_empty());
        let field = field_of(body);
        let (written, understood) = if below_unknown {
            let kept = if is_closer(body) { body } else { REDACTED };
            (kept.to_owned(), true)
        } else {
            written(body, field, owner)
        };
        if body.ends_with(['{', '(', '[']) {
            open.push((indent, field.unwrap_or(""), understood));
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.extend(std::iter::repeat_n(' ', indent));
        out.push_str(&written);
    }
    out
}

/// A name as the debug form writes one: of a field, a type or a variant.
fn is_name(text: &str) -> bool {
    let mut chars = text.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The field a line is the value of: `field: value`.
fn field_of(body: &str) -> Option<&str> {
    let (name, _) = body.split_once(": ")?;
    is_name(name).then_some(name)
}

/// The length of the text literal `body` starts with, quotes included.
fn literal(body: &str) -> Option<usize> {
    let mut chars = body.char_indices();
    if chars.next()?.1 != '"' {
        return None;
    }
    while let Some((at, c)) = chars.next() {
        match c {
            '\\' => {
                chars.next()?;
            }
            '"' => return Some(at + 1),
            _ => {}
        }
    }
    None
}

/// Whether a line ends a list, a map or a structure.
fn is_closer(body: &str) -> bool {
    matches!(body.strip_suffix(',').unwrap_or(body), "]" | "}" | ")")
}

/// Whether `value` begins a list, a map or a structure: a bracket, after the name of a type
/// or a variant or after nothing.
fn is_opener(value: &str) -> bool {
    let Some(before) = value.strip_suffix(['{', '(', '[']) else {
        return false;
    };
    let before = before.trim_end();
    before.is_empty() || is_name(before)
}

/// What a value on one line is.
enum Value {
    /// `None` or an empty collection.
    Absent,
    /// `true`, `false` or the name of a variant.
    Name,
    /// A number; `NaN` and `inf` are numbers.
    Number,
    /// A text literal.
    Text,
    Unknown,
}

fn value_of(value: &str) -> Value {
    let value = value.strip_suffix(',').unwrap_or(value);
    if literal(value) == Some(value.len()) {
        return Value::Text;
    }
    if matches!(value, "None" | "[]" | "{}" | "()") {
        return Value::Absent;
    }
    let digits = value.strip_prefix('-').unwrap_or(value);
    if matches!(digits, "NaN" | "inf") {
        return Value::Number;
    }
    if is_name(value) {
        return Value::Name;
    }
    let number = digits.starts_with(|c: char| c.is_ascii_digit())
        && digits
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '-' | '+'));
    if number {
        Value::Number
    } else {
        Value::Unknown
    }
}

/// What is written of one line that is below no unknown line, and whether it was understood.
/// `field` is the field the line is the value of and `owner` the nearest field above it.
fn written(body: &str, field: Option<&str>, owner: Option<&str>) -> (String, bool) {
    let within = |name: Option<&str>, list: &[&str]| name.is_some_and(|name| list.contains(&name));
    let keep = || (body.to_owned(), true);
    let comma = if body.ends_with(',') { "," } else { "" };
    if is_closer(body) || is_opener(body) {
        return keep();
    }
    // `field: value`.
    if let Some(name) = field {
        let value = &body[name.len() + 2..];
        if is_opener(value) {
            return keep();
        }
        return match value_of(value) {
            Value::Absent => keep(),
            Value::Name if !PAYLOADS.contains(&name) => keep(),
            Value::Number if NUMBERS.contains(&name) => keep(),
            Value::Text if NAMES.contains(&name) => keep(),
            Value::Name | Value::Number => (format!("{name}: {REDACTED}{comma}"), true),
            Value::Text => (format!("{name}: \"{REDACTED}\"{comma}"), true),
            Value::Unknown => (format!("{name}: {REDACTED}"), false),
        };
    }
    // An element of a list, or the content of an option.
    let element = |value: &str| match value_of(value) {
        Value::Absent => Some(value.to_owned()),
        Value::Name if !within(owner, &PAYLOADS) => Some(value.to_owned()),
        Value::Number if within(owner, &NUMBERS) => Some(value.to_owned()),
        Value::Text if within(owner, &NAMES) => Some(value.to_owned()),
        Value::Name | Value::Number => Some(format!("{REDACTED}{comma}")),
        Value::Text => Some(format!("\"{REDACTED}\"{comma}")),
        Value::Unknown => None,
    };
    if let Some(shown) = element(body) {
        return (shown, true);
    }
    // An entry of a map: `key: value`. A key that is a text is never written.
    let Some((key, value)) = body.split_once(": ") else {
        return (REDACTED.to_owned(), false);
    };
    let key = match value_of(key) {
        Value::Number if within(owner, &KEYED) => key.to_owned(),
        Value::Number => REDACTED.to_owned(),
        Value::Text => format!("\"{REDACTED}\""),
        _ => return (REDACTED.to_owned(), false),
    };
    if is_opener(value) {
        return (format!("{key}: {value}"), true);
    }
    match element(value) {
        Some(shown) => (format!("{key}: {shown}"), true),
        None => (format!("{key}: {REDACTED}"), false),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[derive(Debug)]
    #[allow(dead_code)]
    struct Table {
        table_name: Option<String>,
        location: Option<String>,
        columns: Vec<Column>,
        partition_paths: Vec<String>,
        properties: BTreeMap<String, String>,
        per_node_scan_ranges: BTreeMap<i32, Vec<Range>>,
        by_value: BTreeMap<i32, i32>,
        kudu_scan_token: Option<Vec<u8>>,
        strings: Vec<Vec<u8>>,
        row_tuples: Vec<i32>,
        literal: Literal,
        bool_literal: Option<Flag>,
        float_literal: Wrapped,
        high: Wrapped,
        low: Option<Wrapped>,
        kind: Kind,
    }

    #[derive(Debug)]
    #[allow(dead_code)]
    struct Flag {
        value: bool,
    }

    #[derive(Debug)]
    #[allow(dead_code)]
    struct Wrapped(f64);

    #[derive(Debug)]
    #[allow(dead_code)]
    struct Column {
        column_name: String,
        default_value: Option<String>,
    }

    #[derive(Debug)]
    #[allow(dead_code)]
    struct Range {
        full_path: Option<String>,
        offset: i64,
    }

    #[derive(Debug)]
    #[allow(dead_code)]
    struct Literal {
        value: i64,
        scale: f64,
        flag: bool,
    }

    #[derive(Debug)]
    #[allow(dead_code)]
    enum Kind {
        Plain,
    }

    fn table() -> Table {
        Table {
            table_name: Some("orders".to_owned()),
            location: Some("s3://bucket/SECRET-object".to_owned()),
            columns: vec![Column {
                column_name: "id".to_owned(),
                default_value: Some("SECRET \"default\" \\ value".to_owned()),
            }],
            partition_paths: vec!["s3://bucket/SECRET-partition".to_owned()],
            properties: BTreeMap::from([(
                "aws.s3.SECRET-property".to_owned(),
                "SECRET-key".to_owned(),
            )]),
            per_node_scan_ranges: BTreeMap::from([(
                7,
                vec![Range {
                    full_path: Some("s3://bucket/SECRET-range".to_owned()),
                    offset: 4,
                }],
            )]),
            by_value: BTreeMap::from([(987_001, 987_002)]),
            kudu_scan_token: Some(vec![201, 202, 203]),
            strings: vec![vec![211, 212], vec![213]],
            row_tuples: vec![83, 69],
            literal: Literal {
                value: 987_003,
                scale: 2.5,
                flag: true,
            },
            bool_literal: Some(Flag { value: false }),
            float_literal: Wrapped(f64::NAN),
            high: Wrapped(f64::INFINITY),
            low: Some(Wrapped(f64::NEG_INFINITY)),
            kind: Kind::Plain,
        }
    }

    #[test]
    fn only_the_shape_and_the_names_of_a_plan_are_written() {
        let raw = format!("{:#?}", table());
        let written = redact_debug(&raw);
        // No text that is not a name, no key, no byte, no other number, and no value of a
        // literal: not a boolean, not `NaN` and not an infinity.
        for gone in [
            "SECRET",
            "987",
            "201",
            "202",
            "203",
            "211",
            "212",
            "213",
            "value: false",
            "NaN",
            "inf",
        ] {
            assert!(
                raw.contains(gone) && !written.contains(gone),
                "{gone}: {written}"
            );
        }
        // The names, the ids, the positions, the variants and the shape stay.
        for kept in [
            "\"orders\"",
            "column_name: \"id\"",
            "offset: 4",
            "7: [",
            "83,",
            "69,",
            "scale: 2.5",
            "flag: true",
            "kind: Plain",
            "default_value: Some(",
            "full_path: Some(",
            "strings: [",
        ] {
            assert!(written.contains(kept), "{kept} is not in {written}");
        }
        assert_eq!(written.lines().count(), raw.lines().count());
    }

    #[test]
    fn a_line_that_is_not_understood_is_replaced_with_everything_below_it() {
        // A text beside something else on its line; a name and a kept number below such a
        // line; a value that is neither a text, a number nor a name.
        let raw = "Outer {\n    name: Wrapper(\"SECRET-a\", 1) {\n        name: \"SECRET-b\",\n        \
                   node_id: 987,\n        inner: [\n            \"SECRET-c\",\n        ],\n    },\n    \
                   stray \"SECRET-d\" text,\n    name: \"kept\",\n    node_id: 5,\n    \
                   name: \"SECRET-e\" + x,\n    odd: 0xSECRET,\n}";
        let written = redact_debug(raw);
        assert!(
            !written.contains("SECRET") && !written.contains("987"),
            "{written}"
        );
        assert!(written.contains("name: \"kept\",") && written.contains("node_id: 5,"));
        assert_eq!(written.lines().count(), raw.lines().count());
    }
}
