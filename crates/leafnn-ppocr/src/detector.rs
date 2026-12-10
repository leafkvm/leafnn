use std::time::Instant;

use leafnn_rt::LoadedModel;
use leafnn_types::{OcrConfig, OcrTimings, Point, Quad};

use crate::Error;
use crate::geometry::Contour;
use crate::image::RgbImage;
use crate::quant::{InputLut, Quant};

/// The PP-OCR text detector (DB). The model takes one native INT8 NHWC
/// frame and returns the text probability map pixel-unshuffled by 4: output
/// channel `4r + c` at `(y, x)` is the probability at `(4y + r, 4x + c)`.
/// Sixteen channels fill the NPU's INT8 output vector exactly, where a
/// one-channel map would be padded sixteenfold.
pub struct Detector {
    pub model: LoadedModel,
    pub lut: InputLut,
    pub output: Quant,
    /// Model input size; larger frames are scaled down to fit.
    pub width: usize,
    pub height: usize,
}

/// A text probability map in the output's INT8 encoding, and how it maps
/// back to the frame.
pub struct ProbMap {
    pub prob: Vec<i8>,
    pub stride: usize,
    /// Part of the map covered by the frame.
    pub width: usize,
    pub height: usize,
    pub quant: Quant,
    /// Frame size and frame pixels per map pixel.
    pub frame_width: usize,
    pub frame_height: usize,
    pub scale_x: f32,
    pub scale_y: f32,
}

impl Detector {
    /// ImageNet normalization the PP-OCR detectors are trained with, in the
    /// BGR channel order they are fed (see `InputLut`).
    const MEAN: [f32; 3] = [0.485 * 255., 0.456 * 255., 0.406 * 255.];
    const STD: [f32; 3] = [0.229 * 255., 0.224 * 255., 0.225 * 255.];

    pub fn new(model: LoadedModel) -> Result<Self, Error> {
        let (Some(input), Some(output)) = (model.inputs.first(), model.outputs.first()) else {
            return Err(Error::Model(
                "detector needs one input and one output".into(),
            ));
        };
        let [1, 3, h, w] = input.logical_shape[..] else {
            return Err(Error::Model(format!(
                "detector input shape {:?}",
                input.logical_shape
            )));
        };
        if input.physical_shape != [1, 1, h, w, 3] || w % 4 != 0 || h % 4 != 0 {
            return Err(Error::Model(format!(
                "detector native input {:?}",
                input.physical_shape
            )));
        }
        // The native layout may pad the channels to more blocks of 16; the
        // map is in the first.
        let native = &output.physical_shape;
        if output.logical_shape != [1, 16, h / 4, w / 4]
            || native.len() != 5
            || native[0] != 1
            || native[1] == 0
            || native[2..] != [h / 4, w / 4, 16]
        {
            return Err(Error::Model(format!(
                "detector output {:?} (native {:?}) is not a 4x4-unshuffled map",
                output.logical_shape, output.physical_shape
            )));
        }
        Ok(Self {
            lut: InputLut::new(Quant::of(input)?, Self::MEAN, Self::STD),
            output: Quant::of(output)?,
            width: w as usize,
            height: h as usize,
            model,
        })
    }

    pub fn detect(
        &mut self,
        image: &RgbImage,
        config: &OcrConfig,
        timings: &mut OcrTimings,
    ) -> Result<ProbMap, Error> {
        let threads = config.threads.max(1);
        let scale =
            (self.width as f32 / image.width as f32).min(self.height as f32 / image.height as f32);
        let resized;
        let frame = if scale < 1. {
            let start = Instant::now();
            let width = ((image.width as f32 * scale).round() as usize).clamp(1, self.width);
            let height = ((image.height as f32 * scale).round() as usize).clamp(1, self.height);
            resized = image.area_resize(width, height, threads);
            timings.det_resize_ms += start.elapsed().as_secs_f64() * 1e3;
            &resized
        } else {
            image
        };

        let start = Instant::now();
        let (mw, mh) = (self.width, self.height);
        let lut = &self.lut;
        let pad = [lut.table[0][0], lut.table[1][0], lut.table[2][0]];
        self.model.write_input(0, |input| {
            let rows_per = mh.div_ceil(threads);
            std::thread::scope(|scope| {
                for (band, chunk) in input.chunks_mut(rows_per * mw * 3).enumerate() {
                    scope.spawn(move || {
                        for (r, row) in chunk.chunks_exact_mut(mw * 3).enumerate() {
                            let y = band * rows_per + r;
                            // Rows and columns past the frame are padding.
                            let row_bytes = frame.width * 3;
                            let src = frame.data.get(y * row_bytes..(y + 1) * row_bytes);
                            let n = src.map_or(0, <[u8]>::len);
                            lut.convert(src.unwrap_or_default(), &mut row[..n]);
                            for px in row[n..].chunks_exact_mut(3) {
                                px.copy_from_slice(&pad);
                            }
                        }
                    });
                }
            });
        })?;
        let submitted = Instant::now();
        self.model.run()?;
        let finished = Instant::now();
        let prob = self.model.read_output(0, |output| {
            let (qw, qh) = (mw / 4, mh / 4);
            let mut prob = vec![0i8; mw * mh];
            let quads_per = qh.div_ceil(threads);
            std::thread::scope(|scope| {
                for (band, chunk) in prob.chunks_mut(quads_per * 4 * mw).enumerate() {
                    scope.spawn(move || {
                        for (r, rows) in chunk.chunks_exact_mut(4 * mw).enumerate() {
                            let qy = band * quads_per + r;
                            let src = &output[qy * qw * 16..(qy + 1) * qw * 16];
                            for (qx, cell) in src.chunks_exact(16).enumerate() {
                                for (sub, &value) in cell.iter().enumerate() {
                                    rows[(sub / 4) * mw + qx * 4 + sub % 4] = value as i8;
                                }
                            }
                        }
                    });
                }
            });
            prob
        })?;
        timings.det_input_ms += (submitted - start).as_secs_f64() * 1e3;
        timings.det_npu_ms += (finished - submitted).as_secs_f64() * 1e3;
        timings.det_output_ms += finished.elapsed().as_secs_f64() * 1e3;
        Ok(ProbMap {
            prob,
            stride: mw,
            width: frame.width,
            height: frame.height,
            quant: self.output,
            frame_width: image.width,
            frame_height: image.height,
            scale_x: image.width as f32 / frame.width as f32,
            scale_y: image.height as f32 / frame.height as f32,
        })
    }
}

impl ProbMap {
    /// DB post-processing: every 8-connected region above
    /// `config.text_threshold` becomes the minimum-area rectangle around it,
    /// kept if it is large and confident enough and grown by the unclip
    /// ratio. Boxes are emitted in frame coordinates as they are found, top to
    /// bottom by their first pixel.
    pub fn boxes(&self, config: &OcrConfig, mut emit: impl FnMut(Quad)) {
        let threshold = self.quant.quantize(config.text_threshold);
        let (w, h, stride) = (self.width, self.height, self.stride);
        let mut seen = vec![false; stride * h];
        let mut stack = Vec::new();
        for seed in (0..h).flat_map(|y| y * stride..y * stride + w) {
            if seen[seed] || self.prob[seed] <= threshold {
                continue;
            }
            seen[seed] = true;
            stack.push(seed);
            let mut border = Vec::new();
            while let Some(i) = stack.pop() {
                let (x, y) = (i % stride, i / stride);
                let mut edge = false;
                for (dx, dy) in [
                    (-1, -1),
                    (0, -1),
                    (1, -1),
                    (-1, 0),
                    (1, 0),
                    (-1, 1),
                    (0, 1),
                    (1, 1),
                ] {
                    let (nx, ny) = (x.checked_add_signed(dx), y.checked_add_signed(dy));
                    let (Some(nx), Some(ny)) = (nx.filter(|&nx| nx < w), ny.filter(|&ny| ny < h))
                    else {
                        edge = true;
                        continue;
                    };
                    let n = ny * stride + nx;
                    if self.prob[n] <= threshold {
                        edge = true;
                    } else if !seen[n] {
                        seen[n] = true;
                        stack.push(n);
                    }
                }
                if edge {
                    border.push(Point {
                        x: x as f32,
                        y: y as f32,
                    });
                }
            }
            let Some(rect) = (Contour { points: border }).min_area_rect() else {
                continue;
            };
            if rect.width.min(rect.height) < config.min_box_side
                || self
                    .score(rect.corners)
                    .is_none_or(|score| score < config.box_threshold)
            {
                continue;
            }
            let mut quad = rect.unclip(config.unclip_ratio, w as f32, h as f32);
            for p in &mut quad.points {
                p.x = (p.x * self.scale_x).min(self.frame_width as f32);
                p.y = (p.y * self.scale_y).min(self.frame_height as f32);
            }
            emit(quad);
        }
    }

    /// Mean probability of the map pixels inside a convex quadrilateral,
    /// summed a row at a time: each edge bounds x from one side.
    fn score(&self, q: [Point; 4]) -> Option<f32> {
        let min_x = q.iter().map(|p| p.x).fold(f32::MAX, f32::min);
        let max_x = q.iter().map(|p| p.x).fold(f32::MIN, f32::max);
        let min_y = q.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        let max_y = q.iter().map(|p| p.y).fold(f32::MIN, f32::max);
        let (x0, x1) = (
            min_x.floor().max(0.),
            max_x.ceil().min(self.width as f32 - 1.),
        );
        let (mut sum, mut count) = (0i64, 0i64);
        for y in (min_y.floor().max(0.) as usize)..=(max_y.ceil() as usize).min(self.height - 1) {
            let (mut lo, mut hi) = (x0, x1);
            for (i, &a) in q.iter().enumerate() {
                let b = q[(i + 1) % 4];
                // a.cross(b, (x, y)) >= -0.01, solved for x: k x + c >= 0.
                let k = -(b.y - a.y);
                let c = (b.x - a.x) * (y as f32 - a.y) + (b.y - a.y) * a.x + 0.01;
                if k > 0. {
                    lo = lo.max(-c / k);
                } else if k < 0. {
                    hi = hi.min(-c / k);
                } else if c < 0. {
                    hi = lo - 1.;
                }
            }
            let (from, to) = (lo.ceil() as i64, hi.floor() as i64);
            if from <= to {
                let row = y * self.stride;
                sum += self.prob[row + from as usize..=row + to as usize]
                    .iter()
                    .map(|&v| v as i64)
                    .sum::<i64>();
                count += to - from + 1;
            }
        }
        (count > 0).then(|| {
            (sum - self.quant.zero_point as i64 * count) as f32 * self.quant.scale / count as f32
        })
    }
}
