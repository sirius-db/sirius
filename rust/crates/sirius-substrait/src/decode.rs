//! Estimate storage from borrowed wire fields before constructing the protobuf tree.

use crate::Error;
use crate::decode_schema::{SCHEMA, Storage};
use prost::Message;
use prost::encoding::{DecodeContext, WireType, decode_key, skip_field};
use substrait::proto as p;

/// Remaining estimated heap storage for one binary import.
pub(super) struct DecodeBudget {
    remaining: usize,
}

impl DecodeBudget {
    /// Maximum estimated decoder storage for an individual plan.
    pub(super) const LIMIT: usize = 64 * 1024 * 1024;

    /// Start a fresh budget, independent of concurrent imports.
    pub(super) fn new(remaining: usize) -> Self {
        Self { remaining }
    }

    /// Reject excessive expansion before Prost can allocate repeated fields.
    pub(super) fn decode(mut self, bytes: &[u8]) -> Result<p::Plan, Error> {
        self.inspect(bytes, ".substrait.Plan", 0)?;
        p::Plan::decode(bytes).map_err(Error::Decode)
    }

    /// Charge the field before descending into any child messages.
    fn charge(&mut self, bytes: usize) -> Result<(), Error> {
        self.remaining = self
            .remaining
            .checked_sub(bytes)
            .ok_or(Error::Unsupported("Substrait decode budget exceeded"))?;
        Ok(())
    }

    /// Walk borrowed fields with the same nesting ceiling as Prost. Validate each
    /// field against its enclosing slice so a malformed length cannot escape it.
    fn inspect(&mut self, mut bytes: &[u8], name: &str, depth: usize) -> Result<(), Error> {
        Error::require(depth <= 100, "Substrait protobuf nesting limit exceeded")?;
        let schema = SCHEMA
            .get(name)
            .ok_or(Error::Unsupported("Missing Substrait message descriptor"))?;
        // Substrait declares no groups. Skip unknown groups iteratively so they
        // share the enclosing message's nesting limit. Prost checks matching tags.
        let mut groups = 0;
        while !bytes.is_empty() {
            let (tag, wire) = decode_key(&mut bytes).map_err(Error::Decode)?;
            match wire {
                WireType::StartGroup => {
                    groups += 1;
                    Error::require(
                        depth + groups <= 100,
                        "Substrait protobuf nesting limit exceeded",
                    )?;
                    continue;
                }
                WireType::EndGroup if groups > 0 => {
                    groups -= 1;
                    continue;
                }
                _ => {}
            }
            let mut value = bytes;
            skip_field(wire, tag, &mut bytes, DecodeContext::default()).map_err(Error::Decode)?;
            if groups > 0 {
                continue;
            }
            let Some(field) = schema.get(&tag) else {
                continue;
            };
            if wire != WireType::LengthDelimited {
                if matches!(field, Storage::RepeatedScalar) {
                    self.charge(32)?;
                }
                continue;
            }
            // skip_field verified the delimiter and payload fit in this message.
            let length = prost::decode_length_delimiter(&mut value).map_err(Error::Decode)?;
            match field {
                Storage::Message(child) => {
                    // The largest generated message is 712 bytes (ReadRel in
                    // Substrait 0.110). Allow four 1 KiB slots per occurrence
                    // for initial Vec capacity, growth and boxed messages.
                    self.charge(4096)?;
                    self.inspect(&value[..length], child, depth + 1)?;
                }
                // Allow four String/Vec headers, minimum capacity, growth and a copy.
                Storage::Bytes => self.charge(128 + 4 * length)?,
                // Packed scalars can expand to one eight-byte element per wire byte.
                _ => self.charge(32 * length)?,
            }
        }
        Error::require(groups == 0, "Unterminated Substrait protobuf group")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charges_both_encodings_of_repeated_scalars() {
        // RelCommon.Emit.output_mapping with two small indices.
        for bytes in [[0x0a, 2, 0, 1], [0x08, 0, 0x08, 1]] {
            let mut budget = DecodeBudget::new(64);
            budget
                .inspect(&bytes, ".substrait.RelCommon.Emit", 0)
                .unwrap();
            assert_eq!(budget.remaining, 0);
            assert!(matches!(
                DecodeBudget::new(63).inspect(&bytes, ".substrait.RelCommon.Emit", 0),
                Err(Error::Unsupported(_))
            ));
        }
    }

    #[test]
    fn unknown_groups_share_the_message_depth_limit() {
        for groups in [99, 100] {
            // Plan.relations adds one level. Field 15 is unknown in PlanRel.
            let mut bytes = vec![0x1a];
            prost::encode_length_delimiter(2 * groups, &mut bytes).unwrap();
            bytes.extend(std::iter::repeat_n(0x7b, groups));
            bytes.extend(std::iter::repeat_n(0x7c, groups));
            let result = DecodeBudget::new(4096).decode(&bytes);
            if groups == 99 {
                result.unwrap();
            } else {
                assert!(matches!(result, Err(Error::Unsupported(_))));
            }
        }
        // A group cannot be closed outside the enclosing PlanRel.
        assert!(matches!(
            DecodeBudget::new(4096).decode(&[0x1a, 1, 0x7b, 0x7c]),
            Err(Error::Unsupported("Unterminated Substrait protobuf group"))
        ));
    }

    #[test]
    fn nested_fields_cannot_borrow_bytes_from_the_next_message() {
        // The root claims one byte beyond the end of its PlanRel.
        let bytes = [0x1a, 2, 0x12, 1, 0x1a, 0];
        assert!(matches!(
            DecodeBudget::new(8192).decode(&bytes),
            Err(Error::Decode(_))
        ));
    }
}
