// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
//! Dynamic-shape model freezing (`PreparedModel`) and per-shape specialization
//! (`Specializer` -> `ResidentPlan`) over a shared resident weight bank for `leafnn-rt`.

pub mod dynamic;

use rknpu2c_core::backend::rknn_export::RknnIoFfi;
use serde::{Deserialize, Serialize};

pub use dynamic::{
    DimBound, InputShapeBounds, PreparedModel, ResidentPlan, Specializer,
    DEFAULT_UNIFORM_POOL_BYTES, PLAN_ARTIFACT_MAGIC,
};
pub use rknpu2c_core::ir::shape_prop::rewrite_input_shapes;

/// Physical DDR buffer layout for an external I/O tensor binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorLayout {
    /// Standard NPU NC1HWC2 atom layout (`C2 = 16` for 8-bit, `C2 = 8` for FP16).
    Nc1hwc2,
    /// Tight 3-channel RGB NHWC input (no 16-channel zero-padding).
    TightRgbNhwc,
}

/// External input or output tensor binding in the unified NPU DMA arena.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TensorBinding {
    pub name: String,
    pub dims_nhwc: [u32; 4],
    /// Physical hardware shape (`[N, C1, H, W, C2]` or `[N, 1, H, W, 3]`).
    pub physical_shape: Vec<u32>,
    pub layout: TensorLayout,
    pub scale: f32,
    pub zero_point: i32,
    pub is_signed: bool,
    pub is_tight_rgb: bool,
    pub is_fp16: bool,
    /// Offset relative to the start of the Scratch arena.
    pub scratch_off: u32,
    /// Absolute byte offset in the unified NPU DMA arena (`scratch_offset + scratch_off`).
    pub arena_offset: u32,
    pub byte_size: u32,
}

impl TensorBinding {
    pub(crate) fn from_io_meta(meta: &RknnIoFfi, name: String, scratch_offset: u32) -> Self {
        let is_tight_rgb = meta.is_tight_rgb != 0;
        let is_fp16 = meta.is_fp16 != 0;
        let [n, h, w, c] = meta.dims;
        let (layout, physical_shape) = if is_tight_rgb {
            (TensorLayout::TightRgbNhwc, vec![n, 1, h, w, c])
        } else {
            let c2 = if is_fp16 { 8 } else { 16 };
            let c1 = c.div_ceil(c2);
            (TensorLayout::Nc1hwc2, vec![n, c1, h, w, c2])
        };
        Self {
            name,
            dims_nhwc: meta.dims,
            physical_shape,
            layout,
            scale: meta.scale,
            zero_point: meta.zero_point,
            is_signed: meta.is_signed != 0,
            is_tight_rgb,
            is_fp16,
            scratch_off: meta.scratch_off,
            arena_offset: scratch_offset + meta.scratch_off,
            byte_size: meta.byte_size,
        }
    }
}
