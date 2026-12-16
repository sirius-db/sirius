//! Read only the parts of Google's descriptor.proto needed to distinguish
//! embedded messages from opaque bytes and packed scalar fields.

use prost::Message;
use std::collections::HashMap;
use std::sync::LazyLock;
use substrait::proto;

/// Field storage classes indexed by fully qualified protobuf message name and tag.
pub(super) static SCHEMA: LazyLock<HashMap<String, HashMap<u32, Storage>>> = LazyLock::new(|| {
    let descriptor = FileDescriptorSet::decode(proto::FILE_DESCRIPTOR_SET)
        .expect("Substrait embeds a valid descriptor set");
    let mut schema = HashMap::new();
    for file in descriptor.files {
        for message in file.messages {
            message.register(&format!(".{}", file.package), &mut schema);
        }
    }
    schema
});

/// How Prost stores an occurrence of a known field.
pub(super) enum Storage {
    Message(String),
    Bytes,
    RepeatedScalar,
    Scalar,
}

/// The embedded schema is trusted and decoded once, independently of plan data.
#[derive(Message)]
struct FileDescriptorSet {
    #[prost(message, repeated, tag = "1")]
    files: Vec<File>,
}

/// Package and top-level messages of one protobuf source file.
#[derive(Message)]
struct File {
    #[prost(string, tag = "2")]
    package: String,
    #[prost(message, repeated, tag = "4")]
    messages: Vec<Descriptor>,
}

/// A message and the types declared inside it.
#[derive(Message)]
struct Descriptor {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, repeated, tag = "2")]
    fields: Vec<Field>,
    #[prost(message, repeated, tag = "3")]
    nested: Vec<Descriptor>,
}

impl Descriptor {
    /// Resolve nested names once so recursive references need no expansion.
    fn register(self, parent: &str, schema: &mut HashMap<String, HashMap<u32, Storage>>) {
        let name = format!("{parent}.{}", self.name);
        for nested in self.nested {
            nested.register(&name, schema);
        }
        let fields = self
            .fields
            .into_iter()
            .map(|field| (field.number, field.storage()));
        schema.insert(name, fields.collect());
    }
}

/// Wire-compatible subset of google.protobuf.FieldDescriptorProto.
#[derive(Message)]
struct Field {
    #[prost(uint32, tag = "3")]
    number: u32,
    #[prost(int32, tag = "4")]
    label: i32,
    #[prost(int32, tag = "5")]
    kind: i32,
    #[prost(string, tag = "6")]
    type_name: String,
}

impl Field {
    /// Interpret FieldDescriptorProto.Type and Label from descriptor.proto.
    fn storage(self) -> Storage {
        match self.kind {
            11 => Storage::Message(self.type_name),
            9 | 12 => Storage::Bytes,
            _ if self.label == 3 => Storage::RepeatedScalar,
            _ => Storage::Scalar,
        }
    }
}
