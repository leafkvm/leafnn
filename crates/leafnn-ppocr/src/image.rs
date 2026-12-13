use leafnn_types::{Point, Rect};

use crate::Error;

/// An 8-bit RGB image, rows top to bottom without padding.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self, Error> {
        if width == 0 || height == 0 || data.len() != width * height * 3 {
            return Err(Error::Image {
                width,
                height,
                bytes: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// The `region` of the image as an image of its own.
    pub fn crop(&self, region: Rect) -> Result<RgbImage, Error> {
        if region.x0 >= region.x1
            || region.y0 >= region.y1
            || region.x1 > self.width
            || region.y1 > self.height
        {
            return Err(Error::Region {
                region,
                width: self.width,
                height: self.height,
            });
        }
        let row = (region.x1 - region.x0) * 3;
        let mut data = Vec::with_capacity(row * (region.y1 - region.y0));
        for y in region.y0..region.y1 {
            let start = (y * self.width + region.x0) * 3;
            data.extend_from_slice(&self.data[start..start + row]);
        }
        RgbImage::new(region.x1 - region.x0, region.y1 - region.y0, data)
    }

    /// Area-filter downscale (like OpenCV's `INTER_AREA`), in bands of rows
    /// on `threads` threads.
    pub fn area_resize(&self, width: usize, height: usize, threads: usize) -> RgbImage {
        let (wx, wy) = (
            AreaWeights::table(self.width, width),
            AreaWeights::table(self.height, height),
        );
        let mut data = vec![0u8; width * height * 3];
        let rows_per = height.div_ceil(threads.max(1));
        std::thread::scope(|scope| {
            for (band, chunk) in data.chunks_mut(rows_per * width * 3).enumerate() {
                let (wx, wy) = (&wx, &wy);
                scope.spawn(move || {
                    let mut acc = vec![0f32; self.width * 3];
                    for (r, row) in chunk.chunks_exact_mut(width * 3).enumerate() {
                        let y = &wy[band * rows_per + r];
                        acc.fill(0.);
                        for (dy, &weight) in y.weights.iter().enumerate() {
                            let start = (y.first + dy) * self.width * 3;
                            let src = &self.data[start..start + self.width * 3];
                            for (a, &v) in acc.iter_mut().zip(src) {
                                *a += weight * v as f32;
                            }
                        }
                        for (out, x) in row.chunks_exact_mut(3).zip(wx) {
                            let mut px = [0f32; 3];
                            for (dx, &weight) in x.weights.iter().enumerate() {
                                for (c, p) in px.iter_mut().enumerate() {
                                    *p += weight * acc[(x.first + dx) * 3 + c];
                                }
                            }
                            for (o, p) in out.iter_mut().zip(px) {
                                *o = (p + 0.5) as u8;
                            }
                        }
                    }
                });
            }
        });
        RgbImage {
            width,
            height,
            data,
        }
    }

    /// Bilinear resample of the quadrilateral `corners` (top-left first,
    /// clockwise) to a `width` x `height` image: rows interpolate between the
    /// left and right edges.
    pub fn sample_quad(&self, corners: [Point; 4], width: usize, height: usize) -> RgbImage {
        let mut data = vec![0u8; width * height * 3];
        let (max_x, max_y) = ((self.width - 1) as f32, (self.height - 1) as f32);
        let [tl, tr, br, bl] = corners;
        for (y, row) in data.chunks_exact_mut(width * 3).enumerate() {
            let v = (y as f32 + 0.5) / height as f32;
            let (lx, ly) = ((1. - v) * tl.x + v * bl.x, (1. - v) * tl.y + v * bl.y);
            let (rx, ry) = ((1. - v) * tr.x + v * br.x, (1. - v) * tr.y + v * br.y);
            for (x, out) in row.chunks_exact_mut(3).enumerate() {
                let u = (x as f32 + 0.5) / width as f32;
                let sx = (lx + u * (rx - lx) - 0.5).clamp(0., max_x);
                let sy = (ly + u * (ry - ly) - 0.5).clamp(0., max_y);
                let (ix, iy) = (sx as usize, sy as usize);
                let (fx, fy) = (sx - ix as f32, sy - iy as f32);
                let right = if ix + 1 < self.width { 3 } else { 0 };
                let down = if iy + 1 < self.height {
                    self.width * 3
                } else {
                    0
                };
                let p = (iy * self.width + ix) * 3;
                for (c, o) in out.iter_mut().enumerate() {
                    let a = self.data[p + c] as f32;
                    let b = self.data[p + right + c] as f32;
                    let d = self.data[p + down + c] as f32;
                    let e = self.data[p + down + right + c] as f32;
                    let top = a + fx * (b - a);
                    let bottom = d + fx * (e - d);
                    *o = (top + fy * (bottom - top) + 0.5) as u8;
                }
            }
        }
        RgbImage {
            width,
            height,
            data,
        }
    }

    /// Whether both images have the same size and the same pixels in `rect`.
    pub fn same_pixels(&self, other: &RgbImage, rect: Rect) -> bool {
        (self.width, self.height) == (other.width, other.height)
            && rect.x1 <= self.width
            && rect.y1 <= self.height
            && (rect.y0..rect.y1).all(|y| {
                let row = (y * self.width + rect.x0) * 3..(y * self.width + rect.x1) * 3;
                self.data[row.clone()] == other.data[row]
            })
    }
}

/// For one output pixel of an area filter: the first input pixel it covers
/// and the weights (summing to 1) of the input pixels from there on.
struct AreaWeights {
    first: usize,
    weights: Vec<f32>,
}

impl AreaWeights {
    fn table(src: usize, dst: usize) -> Vec<AreaWeights> {
        let ratio = src as f32 / dst as f32;
        (0..dst)
            .map(|j| {
                let (a, b) = (j as f32 * ratio, ((j + 1) as f32 * ratio).min(src as f32));
                let first = a.floor() as usize;
                let weights = (first..src)
                    .take_while(|&i| (i as f32) < b)
                    .map(|i| (b.min((i + 1) as f32) - a.max(i as f32)) / (b - a))
                    .collect();
                AreaWeights { first, weights }
            })
            .collect()
    }
}
