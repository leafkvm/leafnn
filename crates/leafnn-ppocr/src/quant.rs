use leafnn_rt::{TensorBinding, TensorDataType};

use crate::Error;

/// Per-tensor affine INT8 quantization: `real = (q - zero_point) * scale`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quant {
    pub scale: f32,
    pub zero_point: i32,
}

impl Quant {
    /// The quantization of an INT8 tensor (its first scale if per-channel).
    pub fn of(binding: &TensorBinding) -> Result<Self, Error> {
        match (
            binding.data_type,
            binding.scales.first(),
            binding.zero_points.first(),
        ) {
            (TensorDataType::Int8, Some(&scale), Some(&zero_point)) => {
                Ok(Self { scale, zero_point })
            }
            _ => Err(Error::Model(format!(
                "tensor {} is {:?}, expected per-tensor INT8",
                binding.name, binding.data_type
            ))),
        }
    }

    pub fn quantize(self, value: f32) -> i8 {
        ((value / self.scale).round() as i32 + self.zero_point).clamp(-128, 127) as i8
    }
}

/// Lookup from 8-bit pixel values to a model's native INT8 input, with the
/// model's normalization `(value - mean) / std` folded in. PP-OCR models are
/// trained on BGR images, so `table[c]` holds model channel `c` of BGR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputLut {
    pub table: [[u8; 256]; 3],
}

impl InputLut {
    pub fn new(quant: Quant, mean: [f32; 3], std: [f32; 3]) -> Self {
        let mut table = [[0u8; 256]; 3];
        for (c, channel) in table.iter_mut().enumerate() {
            for (v, out) in channel.iter_mut().enumerate() {
                *out = quant.quantize((v as f32 - mean[c]) / std[c]) as u8;
            }
        }
        Self { table }
    }

    /// Converts RGB pixels to native BGR elements.
    pub fn convert(&self, rgb: &[u8], out: &mut [u8]) {
        for (o, p) in out.chunks_exact_mut(3).zip(rgb.chunks_exact(3)) {
            o[0] = self.table[0][p[2] as usize];
            o[1] = self.table[1][p[1] as usize];
            o[2] = self.table[2][p[0] as usize];
        }
    }
}
