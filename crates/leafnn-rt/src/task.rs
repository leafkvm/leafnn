use crate::Error;
use crate::bytes::Le;

/// One program-controller task as the rknpu driver and the hardware read it.
/// Decoded field by field, so parsing does not depend on alignment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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
    /// Bytes per packed descriptor.
    pub const SIZE: usize = 40;

    pub fn parse_all(bytes: &[u8], count: u32) -> Result<Vec<Self>, Error> {
        let used = Self::check_table(bytes, count)?;
        bytes[..used]
            .chunks_exact(Self::SIZE)
            .map(|task| {
                Ok(Self {
                    flags: Le::u32(task, 0)?,
                    operator_index: Le::u32(task, 4)?,
                    enable_mask: Le::u32(task, 8)?,
                    interrupt_mask: Le::u32(task, 12)?,
                    interrupt_clear: Le::u32(task, 16)?,
                    interrupt_status: Le::u32(task, 20)?,
                    register_count: Le::u32(task, 24)?,
                    register_offset: Le::u32(task, 28)?,
                    register_command_address: Le::u64(task, 32)?,
                })
            })
            .collect()
    }

    /// Adds the DMA address of the register commands to every task. The
    /// toolkit stores each task's register command address as an offset into
    /// the register command section.
    pub fn relocate_all(bytes: &mut [u8], count: u32, regcmd_dma_base: u64) -> Result<(), Error> {
        let used = Self::check_table(bytes, count)?;
        for task in bytes[..used].chunks_exact_mut(Self::SIZE) {
            let address = Le::u64(task, 32)?.wrapping_add(regcmd_dma_base);
            task[32..40].copy_from_slice(&address.to_le_bytes());
        }
        Ok(())
    }

    /// Bytes used by `count` descriptors; the rest of the table must be zero.
    fn check_table(bytes: &[u8], count: u32) -> Result<usize, Error> {
        let used = (count as usize)
            .checked_mul(Self::SIZE)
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
        let mut table = vec![0u8; TaskDescriptor::SIZE * 2 + 8];
        table[4..8].copy_from_slice(&1u32.to_le_bytes());
        table[8..12].copy_from_slice(&0x1du32.to_le_bytes());
        table[TaskDescriptor::SIZE + 32..TaskDescriptor::SIZE + 40]
            .copy_from_slice(&0x480u64.to_le_bytes());
        TaskDescriptor::relocate_all(&mut table, 2, 0x1234_0000)?;
        let tasks = TaskDescriptor::parse_all(&table, 2)?;
        assert_eq!(tasks[0].operator_index, 1);
        assert_eq!(tasks[0].enable_mask, 0x1d);
        assert_eq!(tasks[0].register_command_address, 0x1234_0000);
        assert_eq!(tasks[1].register_command_address, 0x1234_0480);

        table[TaskDescriptor::SIZE * 2] = 1;
        assert!(matches!(
            TaskDescriptor::parse_all(&table, 2),
            Err(Error::TaskTable(_))
        ));
        Ok(())
    }
}
