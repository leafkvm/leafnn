// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
//! Dynamic-shape model freezing (`PreparedModel`) and per-shape specialization
//! (`Specializer` -> `ResidentPlan`) over a shared resident weight bank for `leafnn-rt`.

pub mod dynamic;

use rknpu2c_core::backend::rknn_export::RknnIoFfi;
use serde::{Deserialize, Serialize};

pub use dynamic::{
    PreparedModel, ResidentPlan, Specializer, DEFAULT_UNIFORM_POOL_BYTES, PLAN_ARTIFACT_MAGIC,
};
pub use rknpu2c_core::ir::shape_prop::rewrite_input_shapes;

/// External input or output tensor binding relative to the Scratch arena.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TensorBinding {
    pub name: String,
    pub dims_nhwc: [u32; 4],
    pub scale: f32,
    pub zero_point: i32,
    pub is_signed: bool,
    pub is_tight_rgb: bool,
    pub is_fp16: bool,
    pub scratch_off: u32,
    pub byte_size: u32,
}

impl TensorBinding {
    pub(crate) fn from_io_meta(meta: &RknnIoFfi, name: String) -> Self {
        Self {
            name,
            dims_nhwc: meta.dims,
            scale: meta.scale,
            zero_point: meta.zero_point,
            is_signed: meta.is_signed != 0,
            is_tight_rgb: meta.is_tight_rgb != 0,
            is_fp16: meta.is_fp16 != 0,
            scratch_off: meta.scratch_off,
            byte_size: meta.byte_size,
        }
    }
}
