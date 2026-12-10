//! Typed bindings for the Rockchip `/dev/rknpu` misc-device ABI.
//!
//! Layouts and ioctl numbers mirror `drivers/rknpu/include/rknpu_ioctl.h`.
//! They are written out here so the crate cross-compiles without a sysroot
//! carrying the Rockchip headers.

use std::io;
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::sync::Arc;

use nix::fcntl::{OFlag, open};
use nix::sys::stat::Mode;
use rk_dma_buf_mem::{DmaBuffer, MappedDmaBuffer};

nix::ioctl_readwrite!(ioctl_action, b'r', 0x00, Action);
nix::ioctl_readwrite!(ioctl_submit, b'r', 0x01, Submit);
nix::ioctl_readwrite!(ioctl_memory_create, b'r', 0x02, MemoryCreate);
nix::ioctl_readwrite!(ioctl_memory_destroy, b'r', 0x04, MemoryDestroy);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Action {
    pub flags: u32,
    pub value: u32,
}

impl Action {
    pub const GET_DRIVER_VERSION: u32 = 1;
    pub const GET_IOMMU_ENABLED: u32 = 18;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MemoryCreate {
    pub handle: u32,
    pub flags: u32,
    pub size: u64,
    pub object_address: u64,
    pub dma_address: u64,
    pub sram_size: u64,
    pub iommu_domain_id: i32,
    pub core_mask: u32,
}

impl MemoryCreate {
    pub const NON_CONTIGUOUS: u32 = 1;
    pub const CACHEABLE: u32 = 1 << 1;
    pub const KERNEL_MAPPING: u32 = 1 << 3;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MemoryDestroy {
    pub handle: u32,
    pub reserved: u32,
    pub object_address: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SubcoreTask {
    pub task_start: u32,
    pub task_number: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Submit {
    pub flags: u32,
    pub timeout_ms: u32,
    pub task_start: u32,
    pub task_number: u32,
    pub task_counter: u32,
    pub priority: i32,
    pub task_object_address: u64,
    pub iommu_domain_id: u32,
    pub reserved: u32,
    pub task_base_address: u64,
    pub hardware_elapsed_time: i64,
    pub core_mask: u32,
    pub fence_fd: i32,
    pub subcore_tasks: [SubcoreTask; 5],
}

impl Submit {
    /// Run the task table through the program controller.
    pub const JOB_PC: u32 = 1;
    /// Return once queued. The driver then writes nothing back, so this only
    /// makes sense together with `JOB_FENCE_OUT`.
    pub const JOB_NONBLOCK: u32 = 1 << 1;
    /// Alternate the two register groups between consecutive tasks.
    pub const JOB_PINGPONG: u32 = 1 << 2;
    /// Wait inside the ioctl for the `sync_file` in `fence_fd`.
    pub const JOB_FENCE_IN: u32 = 1 << 3;
    /// Return a `sync_file` in `fence_fd` that signals completion (needs a
    /// kernel with `CONFIG_ROCKCHIP_RKNPU_FENCE`).
    pub const JOB_FENCE_OUT: u32 = 1 << 4;
}

/// An open `/dev/rknpu`.
#[derive(Clone, Debug)]
pub struct Device {
    fd: Arc<OwnedFd>,
}

impl Device {
    pub fn open() -> io::Result<Self> {
        let fd = open(
            "/dev/rknpu",
            OFlag::O_RDWR | OFlag::O_CLOEXEC,
            Mode::empty(),
        )?;
        Ok(Self { fd: Arc::new(fd) })
    }

    pub fn action(&self, code: u32) -> io::Result<u32> {
        let mut action = Action {
            flags: code,
            value: 0,
        };
        // SAFETY: the request is _IOWR with an `Action` argument that lives
        // for the whole call.
        unsafe { ioctl_action(self.fd.as_raw_fd(), &mut action) }?;
        Ok(action.value)
    }

    /// Allocates a DMA-BUF of `size` bytes and imports it into the NPU's
    /// address space. `flags` are `MemoryCreate` flags.
    pub fn allocate(&self, size: usize, flags: u32) -> io::Result<Buffer> {
        if size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "empty RKNPU allocation",
            ));
        }
        let memory = DmaBuffer::new(size).map_err(io::Error::from)?;
        // A second, read-only mapping of the same pages: it offers ranged
        // read scopes, which `DmaBuffer` itself does not.
        let readback = MappedDmaBuffer::map_read_only(memory.as_fd(), size)?;
        let mut create = MemoryCreate {
            handle: memory.as_raw_fd() as u32,
            flags,
            size: size as u64,
            ..MemoryCreate::default()
        };
        // SAFETY: as in `action`, with a `MemoryCreate` argument.
        unsafe { ioctl_memory_create(self.fd.as_raw_fd(), &mut create) }?;
        Ok(Buffer {
            device: self.fd.clone(),
            memory,
            readback,
            size,
            object_address: create.object_address,
            dma_address: create.dma_address,
        })
    }

    pub fn submit(&self, submit: &mut Submit) -> io::Result<()> {
        // SAFETY: as in `action`, with a `Submit` argument.
        unsafe { ioctl_submit(self.fd.as_raw_fd(), submit) }?;
        Ok(())
    }
}

/// A DMA-BUF imported into the NPU, released from it on drop.
#[derive(Debug)]
pub struct Buffer {
    device: Arc<OwnedFd>,
    pub memory: DmaBuffer,
    /// A read-only mapping of the same memory, for ranged read scopes.
    pub readback: MappedDmaBuffer,
    pub size: usize,
    /// Driver handle of the import, used by `Submit::task_object_address`.
    pub object_address: u64,
    /// Address of the buffer in the NPU's address space.
    pub dma_address: u64,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let mut destroy = MemoryDestroy {
            object_address: self.object_address,
            ..MemoryDestroy::default()
        };
        // Release the import before the mapping and the DMA-BUF are dropped.
        // SAFETY: the device and the imported buffer are still alive.
        let _ = unsafe { ioctl_memory_destroy(self.device.as_raw_fd(), &mut destroy) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn ioctl_layouts_match_the_kernel_abi() {
        assert_eq!(size_of::<Action>(), 8);
        assert_eq!(size_of::<MemoryCreate>(), 48);
        assert_eq!(size_of::<MemoryDestroy>(), 16);
        assert_eq!(size_of::<SubcoreTask>(), 8);
        assert_eq!(size_of::<Submit>(), 104);
        assert_eq!(align_of::<Submit>(), 8);
        // Request numbers the RV1126B driver accepts.
        assert_eq!(
            nix::request_code_readwrite!(b'r', 0x00, size_of::<Action>()),
            0xc008_7200
        );
        assert_eq!(
            nix::request_code_readwrite!(b'r', 0x01, size_of::<Submit>()),
            0xc068_7201
        );
        assert_eq!(
            nix::request_code_readwrite!(b'r', 0x02, size_of::<MemoryCreate>()),
            0xc030_7202
        );
        assert_eq!(
            nix::request_code_readwrite!(b'r', 0x04, size_of::<MemoryDestroy>()),
            0xc010_7204
        );
    }
}
