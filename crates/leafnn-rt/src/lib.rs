//! Runtime for Rockchip RKNPU models.
//!
//! Loads RKNN v0x1004 containers (what RKNN Toolkit 2 writes with
//! `mini_rknn=True`, e.g. for the RV1126B), places their register commands,
//! weights and scratch memory in one DMA-BUF, and submits the task table to
//! the vendor `rknpu` driver. Tensors are accessed in place, with cache
//! maintenance limited to the tensor's own byte range.

// RKNN files and the rknpu ABI are little-endian and are read in place.
#[cfg(target_endian = "big")]
compile_error!("leafnn-rt supports little-endian targets only");

mod container;
mod half;
mod metadata;
mod task;

#[cfg(target_os = "linux")]
mod driver;
#[cfg(target_os = "linux")]
mod runtime;

pub use container::{Container, FileHeader, ModelHeader};
pub use half::F16;
pub use metadata::{
    ModelMetadata, OperatorInfo, OperatorMetadata, SubgraphMetadata, TensorBinding, TensorDataType,
    TensorFormat, TensorMetadata, TensorRole,
};
pub use task::TaskDescriptor;

#[cfg(target_os = "linux")]
pub use driver::{Action, Buffer, Device, MemoryCreate, SubcoreTask, Submit};
#[cfg(target_os = "linux")]
pub use runtime::{LoadedModel, Runtime};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("truncated data: need {needed} bytes, have {available}")]
    Truncated { needed: usize, available: usize },
    #[error("invalid RKNN magic {0:02x?}")]
    InvalidMagic([u8; 8]),
    #[error("unsupported RKNN container version {0:#x}")]
    UnsupportedVersion(u64),
    #[error("RKNN sizes overflow the address space")]
    SizeOverflow,
    #[error("RKNN declared size is {declared:#x}, but its sections occupy {computed:#x} bytes")]
    InvalidDeclaredSize { declared: u64, computed: usize },
    #[error("malformed RKNN metadata: {0}")]
    Malformed(&'static str),
    #[error("RKNN metadata holds invalid UTF-8")]
    InvalidUtf8,
    #[error("RKNN task table: {0}")]
    TaskTable(&'static str),
    #[error("unsupported RKNN model: {0}")]
    Unsupported(&'static str),
    #[error("model has no {kind} tensor {index}")]
    NoTensor { kind: &'static str, index: usize },
    #[error("tensor {name} ({offset:#x}+{size:#x}) lies outside the model allocation")]
    TensorOutOfRange {
        name: String,
        offset: usize,
        size: usize,
    },
    #[error("FP16 conversion: {elements} elements need {needed} destination bytes, got {got}")]
    F16Length {
        elements: usize,
        needed: usize,
        got: usize,
    },
    #[error("RKNPU driver: {0}")]
    Driver(#[from] std::io::Error),
}
