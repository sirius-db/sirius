//! Conversion of local file URIs into native scan paths.

use crate::Error;
use std::path::{Path, PathBuf};
use substrait::proto as p;

/// A native scan path decoded from an absolute `file:` URI with a local authority
/// (empty or `localhost`) or with no authority.
pub(crate) struct LocalFilePath(PathBuf);

impl AsRef<Path> for LocalFilePath {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl TryFrom<&str> for LocalFilePath {
    type Error = Error;

    fn try_from(uri: &str) -> Result<Self, Error> {
        let (scheme, rest) = uri
            .split_once(':')
            .ok_or(Error::Unsupported("Expected a file URI"))?;
        Error::require(
            scheme.eq_ignore_ascii_case("file")
                && rest.starts_with('/')
                && !rest.contains(['?', '#', '\\'])
                && !rest
                    .bytes()
                    .any(|byte| byte.is_ascii_control() || byte == b' '),
            "Expected an absolute local file URI without query or fragment",
        )?;
        Error::require(!rest.contains('|'), "Escape '|' as %7C in a file URI")?;
        let path = if let Some(authority_path) = rest.strip_prefix("//") {
            let slash = authority_path
                .find('/')
                .ok_or(Error::Unsupported("Missing file path"))?;
            let (host, path) = authority_path.split_at(slash);
            Error::require(
                host.is_empty() || host.eq_ignore_ascii_case("localhost"),
                "Expected local file authority",
            )?;
            path
        } else {
            rest
        };
        for (offset, _) in path.match_indices('%') {
            let escape = path
                .as_bytes()
                .get(offset + 1..offset + 3)
                .filter(|pair| pair.iter().all(u8::is_ascii_hexdigit))
                .ok_or(Error::Unsupported("Invalid percent escape in file URI"))?;
            Error::require(
                !escape.eq_ignore_ascii_case(b"2f")
                    && !(cfg!(windows) && escape.eq_ignore_ascii_case(b"5c")),
                "Escaped path separators are unsupported",
            )?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            // Preserve POSIX path components: resolving ".." can depend on a symlink.
            Ok(Self(
                std::ffi::OsString::from_vec(percent_encoding::percent_decode_str(path).collect())
                    .into(),
            ))
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            url::Url::parse(uri)
                .ok()
                .and_then(|url| url.to_file_path().ok())
                .map(Self)
                .ok_or(Error::Unsupported("Invalid local file URI"))
        }
    }
}

/// Extract the path of a single, whole Parquet file.
impl TryFrom<&p::read_rel::LocalFiles> for LocalFilePath {
    type Error = Error;

    fn try_from(files: &p::read_rel::LocalFiles) -> Result<Self, Error> {
        Error::require(
            files.advanced_extension.is_none(),
            "Local file extensions are unsupported",
        )?;
        let [file] = files.items.as_slice() else {
            return Err(Error::Unsupported("Exactly one local file is supported"));
        };
        Error::require(
            file.start == 0 && file.length == 0 && file.partition_index == 0,
            "Byte ranges and partitioned reads are unsupported",
        )?;
        use p::read_rel::local_files::file_or_files::{FileFormat, PathType};
        Error::require(
            matches!(file.file_format, Some(FileFormat::Parquet(_))),
            "Only Parquet is supported",
        )?;
        let Some(PathType::UriFile(uri)) = &file.path_type else {
            return Err(Error::Unsupported("Expected uri_file"));
        };
        Self::try_from(uri.as_str())
    }
}
