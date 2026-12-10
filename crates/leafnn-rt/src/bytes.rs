//! Bounds-checked little-endian reads shared by the container, metadata and
//! task table parsers.

use crate::Error;

pub struct Le;

impl Le {
    pub fn array<const N: usize>(bytes: &[u8], offset: usize) -> Result<[u8; N], Error> {
        let end = offset.checked_add(N).ok_or(Error::SizeOverflow)?;
        let mut out = [0u8; N];
        out.copy_from_slice(bytes.get(offset..end).ok_or(Error::Truncated {
            needed: end,
            available: bytes.len(),
        })?);
        Ok(out)
    }

    pub fn u16(bytes: &[u8], offset: usize) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(Self::array(bytes, offset)?))
    }

    pub fn u32(bytes: &[u8], offset: usize) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(Self::array(bytes, offset)?))
    }

    pub fn i32(bytes: &[u8], offset: usize) -> Result<i32, Error> {
        Ok(i32::from_le_bytes(Self::array(bytes, offset)?))
    }

    pub fn u64(bytes: &[u8], offset: usize) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(Self::array(bytes, offset)?))
    }
}
