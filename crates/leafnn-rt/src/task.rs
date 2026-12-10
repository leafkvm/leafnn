use bytemuck::{Pod, Zeroable};

use crate::Error;

/// One program-controller task as the rknpu driver and the hardware read it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Pod, Zeroable)]
pub struct TaskDescriptor {
    pub flags: u32,
    pub operator_index: u32,
    pub enable_mask: u32,
    pub interrupt_mask: u32,
    pub interrupt_clear: u32,
    pub interrupt_status: u32,
    pub register_count: u32,
    pub register_offset: u32,
    pub register_command_address: u64,
}

impl TaskDescriptor {
    pub fn parse_all(bytes: &[u8], count: u32) -> Result<Vec<Self>, Error> {
        let used = Self::check_table(bytes, count)?;
        Ok(bytes[..used]
            .chunks_exact(size_of::<Self>())
            .map(bytemuck::pod_read_unaligned)
            .collect())
    }

    /// Adds the DMA address of the register commands to every task. The
    /// toolkit stores each task's register command address as an offset into
    /// the register command section.
    pub fn relocate_all(bytes: &mut [u8], count: u32, regcmd_dma_base: u64) -> Result<(), Error> {
        let used = Self::check_table(bytes, count)?;
        for chunk in bytes[..used].chunks_exact_mut(size_of::<Self>()) {
            let mut task: Self = bytemuck::pod_read_unaligned(chunk);
            task.register_command_address =
                task.register_command_address.wrapping_add(regcmd_dma_base);
            chunk.copy_from_slice(bytemuck::bytes_of(&task));
        }
        Ok(())
    }

    /// Bytes used by `count` descriptors; the rest of the table must be zero.
    fn check_table(bytes: &[u8], count: u32) -> Result<usize, Error> {
        let used = (count as usize)
            .checked_mul(size_of::<Self>())
            .ok_or(Error::SizeOverflow)?;
        if bytes.len() < used {
            return Err(Error::Truncated {
                needed: used,
                available: bytes.len(),
            });
        }
        if bytes[used..].iter().any(|&byte| byte != 0) {
            return Err(Error::TaskTable("nonzero trailing padding"));
        }
        Ok(used)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_relocates() -> Result<(), Error> {
        let mut table = vec![0u8; size_of::<TaskDescriptor>() * 2 + 8];
        table[4..8].copy_from_slice(&1u32.to_le_bytes());
        table[8..12].copy_from_slice(&0x1du32.to_le_bytes());
        table[size_of::<TaskDescriptor>() + 32..size_of::<TaskDescriptor>() + 40]
            .copy_from_slice(&0x480u64.to_le_bytes());
        TaskDescriptor::relocate_all(&mut table, 2, 0x1234_0000)?;
        let tasks = TaskDescriptor::parse_all(&table, 2)?;
        assert_eq!(tasks[0].operator_index, 1);
        assert_eq!(tasks[0].enable_mask, 0x1d);
        assert_eq!(tasks[0].register_command_address, 0x1234_0000);
        assert_eq!(tasks[1].register_command_address, 0x1234_0480);

        table[size_of::<TaskDescriptor>() * 2] = 1;
        assert!(matches!(
            TaskDescriptor::parse_all(&table, 2),
            Err(Error::TaskTable(_))
        ));
        Ok(())
    }
}
