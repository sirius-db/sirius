//! Encodes executed-fragment output into the StarRocks result wire format.
//!
//! StarRocks delivers SELECT results to the FE as a `TResultBatch` whose `rows` are MySQL
//! text-protocol resultset rows: each column value is a length-encoded string, NULL is the single
//! byte `0xFB`. The FE forwards those row bodies straight to the MySQL client.

use arrow_array::temporal_conversions::{as_date, as_datetime};
use arrow_array::types::{Date32Type, TimestampMicrosecondType};
use arrow_array::{
    Array, BooleanArray, Date32Array, Decimal128Array, Float32Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, LargeStringArray, RecordBatch, StringArray,
    StringViewArray, TimestampMicrosecondArray,
};
use arrow_schema::{DataType, TimeUnit};
use starrocks_thrift::data::TResultBatch;
use thrift::protocol::{TBinaryOutputProtocol, TSerializable};

/// The rows of one result packet take at most this many bytes. The FE drops a `fetch_data`
/// response of 2 GiB or more, and a whole result can be larger (TPC-H Q11 at SF100000: 2.6 GB).
pub(crate) const MAX_PACKET_BYTES: usize = 64 << 20;

/// Encodes Arrow result batches into StarRocks `TResultBatch` packets of MySQL text rows.
#[derive(Default)]
pub(crate) struct MysqlResultEncoder {
    /// The rows of the packet being filled, and their bytes.
    rows: Vec<Vec<u8>>,
    bytes: usize,
    packets: Vec<TResultBatch>,
}

impl MysqlResultEncoder {
    /// Encodes `batches` into packets, in row order, numbered from 0 in `packet_seq`. The rows of
    /// a packet take at most `max_packet_bytes`; a larger row is a packet of its own. A result
    /// without rows is one empty packet.
    pub(crate) fn encode(
        batches: &[RecordBatch],
        max_packet_bytes: usize,
    ) -> Result<Vec<TResultBatch>, String> {
        let mut encoder = Self::default();
        for batch in batches {
            encoder.add_batch(batch, max_packet_bytes)?;
        }
        if !encoder.rows.is_empty() || encoder.packets.is_empty() {
            encoder.end_packet();
        }
        Ok(encoder.packets)
    }

    /// Encodes every row of `batch` as a MySQL text row.
    fn add_batch(&mut self, batch: &RecordBatch, max_packet_bytes: usize) -> Result<(), String> {
        let columns = batch.columns();
        for row in 0..batch.num_rows() {
            let mut encoded = MysqlTextRow::default();
            for column in columns {
                encoded.push_cell(Self::render_cell(column.as_ref(), row)?.as_deref());
            }
            let encoded = encoded.into_bytes();
            if !self.rows.is_empty() && self.bytes + encoded.len() > max_packet_bytes {
                self.end_packet();
            }
            self.bytes += encoded.len();
            self.rows.push(encoded);
        }
        Ok(())
    }

    /// Moves the accumulated rows into the next packet.
    ///
    /// `is_compressed = false`: the Rust CN never snappy-compresses result rows yet.
    fn end_packet(&mut self) {
        let rows = std::mem::take(&mut self.rows);
        self.bytes = 0;
        let packet_seq = self.packets.len() as i64;
        self.packets
            .push(TResultBatch::new(rows, false, packet_seq, None));
    }

    /// Renders one column value as raw text bytes, or `None` for SQL NULL.
    fn render_cell(array: &dyn Array, row: usize) -> Result<Option<Vec<u8>>, String> {
        if array.is_null(row) {
            return Ok(None);
        }
        // Render the value as the MySQL client expects in the text protocol: a decimal/string form.
        macro_rules! render_primitive {
            ($ty:ty) => {{
                let typed = Self::downcast::<$ty>(array)?;
                Ok(Some(typed.value(row).to_string().into_bytes()))
            }};
        }
        match array.data_type() {
            DataType::Utf8 => {
                let typed = Self::downcast::<StringArray>(array)?;
                Ok(Some(typed.value(row).as_bytes().to_vec()))
            }
            DataType::Boolean => {
                let typed = Self::downcast::<BooleanArray>(array)?;
                Ok(Some(if typed.value(row) {
                    b"1".to_vec()
                } else {
                    b"0".to_vec()
                }))
            }
            DataType::Int8 => render_primitive!(Int8Array),
            DataType::Int16 => render_primitive!(Int16Array),
            DataType::Int32 => render_primitive!(Int32Array),
            DataType::Int64 => render_primitive!(Int64Array),
            DataType::Float32 => render_primitive!(Float32Array),
            DataType::Float64 => render_primitive!(Float64Array),
            DataType::LargeUtf8 => {
                let typed = Self::downcast::<LargeStringArray>(array)?;
                Ok(Some(typed.value(row).as_bytes().to_vec()))
            }
            DataType::Utf8View => {
                let typed = Self::downcast::<StringViewArray>(array)?;
                Ok(Some(typed.value(row).as_bytes().to_vec()))
            }
            DataType::Decimal128(_, _) => {
                let typed = Self::downcast::<Decimal128Array>(array)?;
                Ok(Some(typed.value_as_string(row).into_bytes()))
            }
            DataType::Date32 => {
                let typed = Self::downcast::<Date32Array>(array)?;
                let date = as_date::<Date32Type>(i64::from(typed.value(row)))
                    .ok_or_else(|| format!("date32 value {} out of range", typed.value(row)))?;
                Ok(Some(date.format("%Y-%m-%d").to_string().into_bytes()))
            }
            // StarRocks DATETIME is timezone-naive wall-clock; a tz-aware timestamp would need
            // offset handling we don't implement, so let `Some(tz)` fall through to the error arm.
            DataType::Timestamp(TimeUnit::Microsecond, None) => {
                let typed = Self::downcast::<TimestampMicrosecondArray>(array)?;
                let value = typed.value(row);
                let datetime = as_datetime::<TimestampMicrosecondType>(value)
                    .ok_or_else(|| format!("timestamp value {value} out of range"))?;
                // MySQL text format; StarRocks omits the fractional part when it is zero.
                let format = if value % 1_000_000 == 0 {
                    "%Y-%m-%d %H:%M:%S"
                } else {
                    "%Y-%m-%d %H:%M:%S%.6f"
                };
                Ok(Some(datetime.format(format).to_string().into_bytes()))
            }
            other => Err(format!(
                "result encoding for arrow type {other:?} is not implemented yet"
            )),
        }
    }

    /// Downcasts an Arrow array to a concrete type, mapping a mismatch to a descriptive error.
    fn downcast<T: 'static>(array: &dyn Array) -> Result<&T, String> {
        array.as_any().downcast_ref::<T>().ok_or_else(|| {
            format!(
                "arrow array did not downcast to {}",
                std::any::type_name::<T>()
            )
        })
    }
}

/// One MySQL text-protocol resultset row: a sequence of length-encoded column values.
#[derive(Default)]
struct MysqlTextRow {
    buf: Vec<u8>,
}

impl MysqlTextRow {
    /// Appends one column value as a MySQL length-encoded string, or the NULL sentinel `0xFB`.
    fn push_cell(&mut self, value: Option<&[u8]>) {
        match value {
            Some(bytes) => {
                self.push_length(bytes.len());
                self.buf.extend_from_slice(bytes);
            }
            None => self.buf.push(0xFB),
        }
    }

    /// Writes a MySQL `length-encoded integer` prefix. `0xFB` is reserved for NULL, so a one-byte
    /// length never reaches 251.
    fn push_length(&mut self, len: usize) {
        if len < 251 {
            self.buf.push(len as u8);
        } else if len < 1 << 16 {
            self.buf.push(0xFC);
            self.buf.extend_from_slice(&(len as u16).to_le_bytes());
        } else if len < 1 << 24 {
            self.buf.push(0xFD);
            self.buf.extend_from_slice(&(len as u32).to_le_bytes()[..3]);
        } else {
            self.buf.push(0xFE);
            self.buf.extend_from_slice(&(len as u64).to_le_bytes());
        }
    }

    /// Consumes the row into its encoded bytes.
    fn into_bytes(self) -> Vec<u8> {
        self.buf
    }
}

/// Serializes a thrift value with the binary protocol the FE expects for BRPC attachments.
pub(crate) trait ThriftBinary {
    /// Serializes `self` to thrift binary-protocol bytes.
    fn to_binary(&self) -> Result<Vec<u8>, String>;
}

impl<T: TSerializable> ThriftBinary for T {
    fn to_binary(&self) -> Result<Vec<u8>, String> {
        // A plain growable buffer: result batches can be arbitrarily large, so a fixed-capacity
        // channel would truncate (surface as a transport error) on big results.
        let mut buffer = Vec::new();
        let mut protocol = TBinaryOutputProtocol::new(&mut buffer, true);
        self.write_to_out_protocol(&mut protocol)
            .map_err(|err| format!("failed to serialize thrift value: {err}"))?;
        Ok(buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow_array::ArrayRef;
    use arrow_schema::{Field, Schema};

    #[test]
    fn encodes_length_prefixed_text_rows() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, true),
            Field::new("s", DataType::Utf8, true),
        ]));
        let ids: ArrayRef = Arc::new(Int64Array::from(vec![Some(42), None]));
        let names: ArrayRef = Arc::new(StringArray::from(vec![Some("hi"), Some("x")]));
        let batch = RecordBatch::try_new(schema, vec![ids, names]).unwrap();

        let result = &MysqlResultEncoder::encode(&[batch], MAX_PACKET_BYTES).unwrap()[0];

        assert_eq!(result.rows.len(), 2);
        // Row 0: "42" (len 2) then "hi" (len 2).
        assert_eq!(result.rows[0], vec![0x02, b'4', b'2', 0x02, b'h', b'i']);
        // Row 1: NULL int (0xFB) then "x" (len 1).
        assert_eq!(result.rows[1], vec![0xFB, 0x01, b'x']);
    }

    #[test]
    fn encodes_decimal_date_and_timestamp_as_text() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("d", DataType::Decimal128(15, 2), true),
            Field::new("day", DataType::Date32, true),
            Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        ]));
        let decimals: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(-123456), None, None])
                .with_precision_and_scale(15, 2)
                .unwrap(),
        );
        // 10471 days = 1998-09-02.
        let days: ArrayRef = Arc::new(Date32Array::from(vec![Some(10471), Some(0), Some(0)]));
        let stamps: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![
            Some(904_694_400_000_000),
            Some(1_500_000),
            // Sub-millisecond fractional part exercises %.6f leading-zero padding.
            Some(1_500),
        ]));
        let batch = RecordBatch::try_new(schema, vec![decimals, days, stamps]).unwrap();

        let result = &MysqlResultEncoder::encode(&[batch], MAX_PACKET_BYTES).unwrap()[0];

        let cells = |row: &[u8]| -> Vec<String> {
            // All test values are short, so every cell is a one-byte length prefix.
            let mut cells = Vec::new();
            let mut idx = 0;
            while idx < row.len() {
                if row[idx] == 0xFB {
                    cells.push("NULL".to_string());
                    idx += 1;
                } else {
                    let len = row[idx] as usize;
                    cells.push(String::from_utf8(row[idx + 1..idx + 1 + len].to_vec()).unwrap());
                    idx += 1 + len;
                }
            }
            cells
        };
        assert_eq!(
            cells(&result.rows[0]),
            vec!["-1234.56", "1998-09-02", "1998-09-02 00:00:00"]
        );
        assert_eq!(
            cells(&result.rows[1]),
            vec!["NULL", "1970-01-01", "1970-01-01 00:00:01.500000"]
        );
        assert_eq!(
            cells(&result.rows[2]),
            vec!["NULL", "1970-01-01", "1970-01-01 00:00:00.001500"]
        );
    }

    #[test]
    fn long_value_uses_two_byte_length_prefix() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));
        let long = "z".repeat(300);
        let col: ArrayRef = Arc::new(StringArray::from(vec![Some(long.as_str())]));
        let batch = RecordBatch::try_new(schema, vec![col]).unwrap();

        let result = &MysqlResultEncoder::encode(&[batch], MAX_PACKET_BYTES).unwrap()[0];

        // 300 = 0x012C, encoded as 0xFC then little-endian u16.
        assert_eq!(&result.rows[0][..3], &[0xFC, 0x2C, 0x01]);
        assert_eq!(result.rows[0].len(), 3 + 300);
    }

    #[test]
    fn splits_rows_into_packets_under_the_byte_limit() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));
        // Each row encodes to 3 bytes; the fourth to 9.
        let batch = |values: &[&str]| {
            let col: ArrayRef = Arc::new(StringArray::from(values.to_vec()));
            RecordBatch::try_new(schema.clone(), vec![col]).unwrap()
        };
        let batches = [batch(&["aa", "bb", "cc"]), batch(&["dddddddd", "ee"])];

        let packets = MysqlResultEncoder::encode(&batches, 6).unwrap();

        // Two rows fit in 6 bytes; the long row is over the limit and travels alone.
        let rows: Vec<usize> = packets.iter().map(|packet| packet.rows.len()).collect();
        assert_eq!(rows, vec![2, 1, 1, 1]);
        let seqs: Vec<i64> = packets.iter().map(|packet| packet.packet_seq).collect();
        assert_eq!(seqs, vec![0, 1, 2, 3]);
        let all: Vec<&[u8]> = packets
            .iter()
            .flat_map(|packet| packet.rows.iter().map(Vec::as_slice))
            .collect();
        assert_eq!(all[0], &[0x02, b'a', b'a']);
        assert_eq!(all[2], &[0x02, b'c', b'c']);
        assert_eq!(all[4], &[0x02, b'e', b'e']);
    }

    #[test]
    fn a_result_without_rows_is_one_empty_packet() {
        let packets = MysqlResultEncoder::encode(&[], MAX_PACKET_BYTES).unwrap();
        assert_eq!(packets.len(), 1);
        assert!(packets[0].rows.is_empty());
        assert_eq!(packets[0].packet_seq, 0);
    }
}
