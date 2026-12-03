use crate::Error;
use std::path::{Path, PathBuf};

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
            let escape = path.as_bytes().get(offset + 1..offset + 3);
            Error::require(
                escape.is_some_and(|pair| pair.iter().all(u8::is_ascii_hexdigit)),
                "Invalid percent escape in file URI",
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
