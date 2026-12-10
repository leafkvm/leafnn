use std::ops::Range;

use crate::Error;
use crate::bytes::Le;
use crate::metadata::ModelMetadata;
use crate::task::TaskDescriptor;

/// Metadata from the first 64 bytes of an RKNN file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FileHeader {
    pub version: u64,
    /// Bytes following the file header, excluding any signature trailer.
    pub declared_size: u64,
    /// Values whose purpose is not known, kept for diagnostics.
    pub reserved: [u64; 5],
}

/// Section sizes from the second 64 bytes of an RKNN file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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
    const FILE_HEADER_SIZE: usize = 64;
    const HEADERS_SIZE: usize = 128;

    pub fn parse(bytes: Vec<u8>) -> Result<Self, Error> {
        if bytes.len() < Self::HEADERS_SIZE {
            return Err(Error::Truncated {
                needed: Self::HEADERS_SIZE,
                available: bytes.len(),
            });
        }
        let magic: [u8; 8] = Le::array(&bytes, 0)?;
        if magic != Self::MAGIC {
            return Err(Error::InvalidMagic(magic));
        }
        let version = Le::u64(&bytes, 8)?;
        if version != Self::VERSION {
            return Err(Error::UnsupportedVersion(version));
        }
        let mut file_reserved = [0u64; 5];
        for (index, value) in file_reserved.iter_mut().enumerate() {
            *value = Le::u64(&bytes, 24 + index * 8)?;
        }
        let file_header = FileHeader {
            version,
            declared_size: Le::u64(&bytes, 16)?,
            reserved: file_reserved,
        };
        let mut model_reserved = [0u32; 9];
        for (index, value) in model_reserved.iter_mut().enumerate() {
            *value = Le::u32(&bytes, 92 + index * 4)?;
        }
        let model_header = ModelHeader {
            config_size: Le::u32(&bytes, 64)?,
            task_size: Le::u32(&bytes, 68)?,
            task_count: Le::u32(&bytes, 72)?,
            regcmd_size: Le::u32(&bytes, 76)?,
            internal_size: Le::u32(&bytes, 80)?,
            weight_size: Le::u32(&bytes, 84)?,
            misc_size: Le::u32(&bytes, 88)?,
            reserved: model_reserved,
        };

        let mut sections: [Range<usize>; 5] = Default::default();
        let sizes = [
            model_header.task_size,
            model_header.regcmd_size,
            model_header.misc_size,
            model_header.weight_size,
            model_header.config_size,
        ];
        let mut cursor = Self::HEADERS_SIZE;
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
        let computed = cursor - Self::FILE_HEADER_SIZE;
        if file_header.declared_size != computed as u64 {
            return Err(Error::InvalidDeclaredSize {
                declared: file_header.declared_size,
                computed,
            });
        }
        let [tasks, regcmd, misc, weights, config] = sections;
        if Le::array::<4>(&bytes, config.start + 4)? != *b"RKNN" {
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
