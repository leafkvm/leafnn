use std::ops::Range;

use bytemuck::{Pod, Zeroable};

use crate::Error;
use crate::metadata::ModelMetadata;
use crate::task::TaskDescriptor;

/// The first 64 bytes of an RKNN file.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Pod, Zeroable)]
pub struct FileHeader {
    pub magic: [u8; 8],
    pub version: u64,
    /// Bytes following the file header, excluding any signature trailer.
    pub declared_size: u64,
    /// Values whose purpose is not known, kept for diagnostics.
    pub reserved: [u64; 5],
}

/// Section sizes: the second 64 bytes of an RKNN file.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Pod, Zeroable)]
pub struct ModelHeader {
    pub config_size: u32,
    pub task_size: u32,
    pub task_count: u32,
    pub regcmd_size: u32,
    /// NPU scratch memory needed at run time; it is not stored in the file.
    pub internal_size: u32,
    pub weight_size: u32,
    pub misc_size: u32,
    pub reserved: [u32; 9],
}

/// A validated RKNN v0x1004 container. Sections are byte ranges of `bytes`,
/// in file order: tasks, register commands, misc, weights, configuration
/// FlatBuffer, then an optional signature trailer.
#[derive(Clone, Debug)]
pub struct Container {
    pub bytes: Vec<u8>,
    pub file_header: FileHeader,
    pub model_header: ModelHeader,
    pub tasks: Range<usize>,
    pub regcmd: Range<usize>,
    pub misc: Range<usize>,
    pub weights: Range<usize>,
    pub config: Range<usize>,
    pub signature: Range<usize>,
}

impl Container {
    pub const VERSION: u64 = 0x1004;
    const MAGIC: [u8; 8] = *b"RKNN\0\0\0\0";

    pub fn parse(bytes: Vec<u8>) -> Result<Self, Error> {
        let file_end = size_of::<FileHeader>();
        let headers_end = file_end + size_of::<ModelHeader>();
        let Some(headers) = bytes.get(..headers_end) else {
            return Err(Error::Truncated {
                needed: headers_end,
                available: bytes.len(),
            });
        };
        let file_header: FileHeader = bytemuck::pod_read_unaligned(&headers[..file_end]);
        let model_header: ModelHeader = bytemuck::pod_read_unaligned(&headers[file_end..]);
        if file_header.magic != Self::MAGIC {
            return Err(Error::InvalidMagic(file_header.magic));
        }
        if file_header.version != Self::VERSION {
            return Err(Error::UnsupportedVersion(file_header.version));
        }

        let mut sections: [Range<usize>; 5] = Default::default();
        let sizes = [
            model_header.task_size,
            model_header.regcmd_size,
            model_header.misc_size,
            model_header.weight_size,
            model_header.config_size,
        ];
        let mut cursor = headers_end;
        for (section, size) in sections.iter_mut().zip(sizes) {
            let end = cursor
                .checked_add(size as usize)
                .ok_or(Error::SizeOverflow)?;
            if end > bytes.len() {
                return Err(Error::Truncated {
                    needed: end,
                    available: bytes.len(),
                });
            }
            *section = cursor..end;
            cursor = end;
        }
        let computed = cursor - file_end;
        if file_header.declared_size != computed as u64 {
            return Err(Error::InvalidDeclaredSize {
                declared: file_header.declared_size,
                computed,
            });
        }
        let [tasks, regcmd, misc, weights, config] = sections;
        if bytes.get(config.start + 4..config.start + 8) != Some(b"RKNN".as_slice()) {
            return Err(Error::Malformed("configuration FlatBuffer identifier"));
        }
        Ok(Self {
            signature: cursor..bytes.len(),
            bytes,
            file_header,
            model_header,
            tasks,
            regcmd,
            misc,
            weights,
            config,
        })
    }

    /// Graph and tensor metadata from the configuration FlatBuffer.
    pub fn metadata(&self) -> Result<ModelMetadata, Error> {
        ModelMetadata::parse(&self.bytes[self.config.clone()])
    }

    /// The hardware task descriptors.
    pub fn task_descriptors(&self) -> Result<Vec<TaskDescriptor>, Error> {
        TaskDescriptor::parse_all(
            &self.bytes[self.tasks.clone()],
            self.model_header.task_count,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header-only container: 128 header bytes and an 8-byte configuration
    /// section with the FlatBuffer identifier.
    fn minimal() -> Vec<u8> {
        let mut bytes = vec![0u8; 136];
        bytes[..8].copy_from_slice(b"RKNN\0\0\0\0");
        bytes[8..16].copy_from_slice(&Container::VERSION.to_le_bytes());
        bytes[16..24].copy_from_slice(&72u64.to_le_bytes());
        bytes[64..68].copy_from_slice(&8u32.to_le_bytes());
        bytes[132..136].copy_from_slice(b"RKNN");
        bytes
    }

    #[test]
    fn parses_section_layout() -> Result<(), Error> {
        let container = Container::parse(minimal())?;
        assert_eq!(container.config, 128..136);
        assert_eq!(container.signature, 136..136);
        Ok(())
    }

    #[test]
    fn rejects_bad_headers() {
        let mut bytes = minimal();
        bytes[0] = b'X';
        assert!(matches!(
            Container::parse(bytes),
            Err(Error::InvalidMagic(_))
        ));

        let mut bytes = minimal();
        bytes[8..16].copy_from_slice(&0x1003u64.to_le_bytes());
        assert!(matches!(
            Container::parse(bytes),
            Err(Error::UnsupportedVersion(0x1003))
        ));

        let mut bytes = minimal();
        bytes.truncate(135);
        assert!(matches!(
            Container::parse(bytes),
            Err(Error::Truncated { .. })
        ));

        let mut bytes = minimal();
        bytes[16..24].copy_from_slice(&71u64.to_le_bytes());
        assert!(matches!(
            Container::parse(bytes),
            Err(Error::InvalidDeclaredSize { .. })
        ));
    }
}
