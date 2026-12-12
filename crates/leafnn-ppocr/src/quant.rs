use leafnn_rt::{TensorBinding, TensorDataType};
use leafnn_types::{ChannelOrder, ImageInput};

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
/// model's normalization folded in: `table[c]` maps a pixel value to model
/// channel `c`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputLut {
    pub table: [[u8; 256]; 3],
    pub order: ChannelOrder,
    /// The padding pixel, encoded.
    pub pad: [u8; 3],
}

impl InputLut {
    pub fn new(quant: Quant, input: &ImageInput) -> Self {
        let mut table = [[0u8; 256]; 3];
        for (c, channel) in table.iter_mut().enumerate() {
            for (v, out) in channel.iter_mut().enumerate() {
                *out = quant.quantize((v as f32 - input.mean[c]) / input.std[c]) as u8;
            }
        }
        let pad = [0, 1, 2].map(|c| table[c][input.pad as usize]);
        Self {
            table,
            order: input.order,
            pad,
        }
    }

    /// Converts RGB pixels to native elements in the model's channel order.
    pub fn convert(&self, rgb: &[u8], out: &mut [u8]) {
        let [t0, t1, t2] = &self.table;
        let pixels = out.chunks_exact_mut(3).zip(rgb.chunks_exact(3));
        match self.order {
            ChannelOrder::Rgb => {
                for (o, p) in pixels {
                    o[0] = t0[p[0] as usize];
                    o[1] = t1[p[1] as usize];
                    o[2] = t2[p[2] as usize];
                }
            }
            ChannelOrder::Bgr => {
                for (o, p) in pixels {
                    o[0] = t0[p[2] as usize];
                    o[1] = t1[p[1] as usize];
                    o[2] = t2[p[0] as usize];
                }
            }
        }
    }
}
