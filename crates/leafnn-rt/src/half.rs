//! IEEE 754 half precision for filling and reading FP16 tensors.
//!
//! The RV1126B's Cortex-A53 has no FP16 arithmetic (no `FEAT_FP16`), so
//! integer-to-half conversion widens to `f32` and narrows with `FCVTN`. Slice
//! conversions use NEON on aarch64 and give the same results as the scalar
//! conversion on every input.

use crate::Error;

/// An IEEE 754 binary16 bit pattern.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct F16(pub u16);

impl F16 {
    /// Exact for every input.
    pub fn to_f32(self) -> f32 {
        let value = self.0;
        let sign = u32::from(value & 0x8000) << 16;
        let exponent = u32::from((value >> 10) & 0x1f);
        let fraction = u32::from(value & 0x3ff);
        let bits = if exponent == 0 {
            if fraction == 0 {
                sign
            } else {
                // Subnormal: shift the leading one into place.
                let mut fraction = fraction;
                let mut exponent = 113u32;
                while fraction & 0x400 == 0 {
                    fraction <<= 1;
                    exponent -= 1;
                }
                sign | (exponent << 23) | ((fraction & 0x3ff) << 13)
            }
        } else if exponent == 31 {
            sign | 0x7f80_0000 | (fraction << 13)
        } else {
            sign | ((exponent + 112) << 23) | (fraction << 13)
        };
        f32::from_bits(bits)
    }

    /// Rounds to nearest; overflows to infinity, underflows to zero.
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mantissa = bits & 0x7f_ffff;
        if exponent <= 0 {
            if exponent < -10 {
                return Self(sign);
            }
            let mantissa = mantissa | 0x80_0000;
            let shift = 14 - exponent;
            let rounded = (mantissa + (1 << (shift - 1))) >> shift;
            return Self(sign | rounded as u16);
        }
        if exponent >= 31 {
            return Self(sign | 0x7c00);
        }
        let rounded = mantissa + 0x1000;
        if rounded & 0x80_0000 != 0 {
            let next = exponent + 1;
            return Self(
                sign | if next >= 31 {
                    0x7c00
                } else {
                    (next as u16) << 10
                },
            );
        }
        Self(sign | ((exponent as u16) << 10) | ((rounded >> 13) as u16))
    }

    /// The little-endian element at the start of `bytes`.
    pub fn read_le(bytes: &[u8]) -> Option<f32> {
        let pair = bytes.get(..2)?;
        Some(Self(u16::from_le_bytes([pair[0], pair[1]])).to_f32())
    }

    /// UINT8 samples to little-endian FP16, `value * scale + bias` first
    /// (fused, so the only rounding is the narrowing). `scale = 1, bias = 0`
    /// is exact.
    pub fn fill_from_u8(src: &[u8], scale: f32, bias: f32, dst: &mut [u8]) -> Result<(), Error> {
        Self::check(src.len(), dst)?;
        let done = Neon::u8_blocks(src, scale, bias, dst);
        for (index, &value) in src.iter().enumerate().skip(done) {
            let bits = Self::from_f32(f32::from(value).mul_add(scale, bias)).0;
            dst[index * 2..index * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
        Ok(())
    }

    /// INT8 samples (bytes read as two's complement) to little-endian FP16,
    /// without dequantization. Exact.
    pub fn fill_from_i8(src: &[u8], dst: &mut [u8]) -> Result<(), Error> {
        Self::check(src.len(), dst)?;
        let done = Neon::i8_blocks(src, dst);
        for (index, &value) in src.iter().enumerate().skip(done) {
            let bits = Self::from_f32(f32::from(value as i8)).0;
            dst[index * 2..index * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
        Ok(())
    }

    fn check(elements: usize, dst: &[u8]) -> Result<(), Error> {
        if dst.len() != elements * 2 {
            return Err(Error::F16Length {
                elements,
                needed: elements * 2,
                got: dst.len(),
            });
        }
        Ok(())
    }
}

/// Whole 16-element blocks; returns how many leading elements were converted
/// and leaves the rest to the scalar tail. Elsewhere than aarch64 it converts
/// none, so every target runs the scalar path.
struct Neon;

#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
impl Neon {
    fn u8_blocks(_src: &[u8], _scale: f32, _bias: f32, _dst: &mut [u8]) -> usize {
        0
    }

    fn i8_blocks(_src: &[u8], _dst: &mut [u8]) -> usize {
        0
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
impl Neon {
    fn u8_blocks(src: &[u8], scale: f32, bias: f32, dst: &mut [u8]) -> usize {
        for (input, output) in src.chunks_exact(16).zip(dst.chunks_exact_mut(32)) {
            // SAFETY: `input` is 16 bytes and `output` 32, exactly what the
            // block reads and writes; NEON loads and stores need no alignment.
            unsafe { Self::u8_block(input.as_ptr(), scale, bias, output.as_mut_ptr()) }
        }
        src.len() / 16 * 16
    }

    fn i8_blocks(src: &[u8], dst: &mut [u8]) -> usize {
        for (input, output) in src.chunks_exact(16).zip(dst.chunks_exact_mut(32)) {
            // SAFETY: as in `u8_blocks`.
            unsafe { Self::i8_block(input.as_ptr(), output.as_mut_ptr()) }
        }
        src.len() / 16 * 16
    }

    /// # Safety
    /// `src` must be readable for 16 bytes and `dst` writable for 32.
    #[target_feature(enable = "neon")]
    unsafe fn u8_block(src: *const u8, scale: f32, bias: f32, dst: *mut u8) {
        use std::arch::aarch64::*;
        // SAFETY: the caller guarantees the 16 readable bytes.
        let bytes = unsafe { vld1q_u8(src) };
        let low = vmovl_u8(vget_low_u8(bytes));
        let high = vmovl_high_u8(bytes);
        let offset = vdupq_n_f32(bias);
        // `FMLA` by scalar: the product is not rounded before the add.
        let affine = |value| vfmaq_n_f32(offset, vcvtq_f32_u32(value), scale);
        let first = vcvt_high_f16_f32(
            vcvt_f16_f32(affine(vmovl_u16(vget_low_u16(low)))),
            affine(vmovl_high_u16(low)),
        );
        let second = vcvt_high_f16_f32(
            vcvt_f16_f32(affine(vmovl_u16(vget_low_u16(high)))),
            affine(vmovl_high_u16(high)),
        );
        // SAFETY: the caller guarantees the 32 writable bytes.
        unsafe {
            vst1q_u8(dst, vreinterpretq_u8_f16(first));
            vst1q_u8(dst.add(16), vreinterpretq_u8_f16(second));
        }
    }

    /// # Safety
    /// `src` must be readable for 16 bytes and `dst` writable for 32.
    #[target_feature(enable = "neon")]
    unsafe fn i8_block(src: *const u8, dst: *mut u8) {
        use std::arch::aarch64::*;
        // SAFETY: the caller guarantees the 16 readable bytes.
        let bytes = vreinterpretq_s8_u8(unsafe { vld1q_u8(src) });
        let low = vmovl_s8(vget_low_s8(bytes));
        let high = vmovl_high_s8(bytes);
        let first = vcvt_high_f16_f32(
            vcvt_f16_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(low)))),
            vcvtq_f32_s32(vmovl_high_s16(low)),
        );
        let second = vcvt_high_f16_f32(
            vcvt_f16_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(high)))),
            vcvtq_f32_s32(vmovl_high_s16(high)),
        );
        // SAFETY: the caller guarantees the 32 writable bytes.
        unsafe {
            vst1q_u8(dst, vreinterpretq_u8_f16(first));
            vst1q_u8(dst.add(16), vreinterpretq_u8_f16(second));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_representative_values() {
        for (bits, value) in [
            (0x0000, 0.0),
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x3555, 0.333_251_95),
            (0x7c00, f32::INFINITY),
        ] {
            assert_eq!(F16(bits).to_f32(), value);
            assert_eq!(F16::from_f32(value), F16(bits));
        }
        assert_eq!(F16::from_f32(1.0e30), F16(0x7c00));
        assert_eq!(F16::from_f32(-1.0e30), F16(0xfc00));
        assert_eq!(F16::from_f32(1.0e-30), F16(0));
        assert_eq!(F16(1).to_f32(), 5.960_464_5e-8);
        assert_eq!(F16::read_le(&[0x00, 0x3c]), Some(1.0));
        assert_eq!(F16::read_le(&[0x00]), None);
    }

    #[test]
    fn round_trips_every_finite_pattern() {
        for bits in 0..=u16::MAX {
            if (bits >> 10) & 0x1f != 31 {
                assert_eq!(
                    F16::from_f32(F16(bits).to_f32()),
                    F16(bits),
                    "pattern {bits:#06x}"
                );
            }
        }
    }

    /// Lengths around the 16-element block, every byte value, and an affine
    /// map that is not exactly representable.
    #[test]
    fn slice_conversions_match_scalar() -> Result<(), Error> {
        let (scale, bias) = (1.0 / 255.0, -0.485 / 0.229);
        for length in (0..40).chain([256]) {
            let src: Vec<u8> = (0..length).map(|i| (i * 7 + 1) as u8).collect();
            let mut dst = vec![0u8; length * 2];
            F16::fill_from_u8(&src, scale, bias, &mut dst)?;
            for (i, &v) in src.iter().enumerate() {
                let expected = F16::from_f32(f32::from(v).mul_add(scale, bias)).to_f32();
                assert_eq!(
                    F16::read_le(&dst[i * 2..]),
                    Some(expected),
                    "length {length} at {i}"
                );
            }
            F16::fill_from_i8(&src, &mut dst)?;
            for (i, &v) in src.iter().enumerate() {
                assert_eq!(F16::read_le(&dst[i * 2..]), Some(f32::from(v as i8)));
            }
        }
        assert!(matches!(
            F16::fill_from_i8(&[0; 4], &mut [0; 6]),
            Err(Error::F16Length { .. })
        ));
        Ok(())
    }
}
