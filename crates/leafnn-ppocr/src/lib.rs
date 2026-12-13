//! PP-OCR text detection and recognition on the RKNPU.
//!
//! A detector runs on the whole frame or region, picked by its size (and
//! scaled down to the model's input size if larger). Boxes stream from DB post-processing straight into
//! recognition, where lines are resampled, split where too long, packed side
//! by side into the recognizer's input and decoded while the next input runs.

mod detector;
mod geometry;
mod image;
mod quant;
mod recognizer;

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Instant;

use leafnn_rt::Runtime;
use leafnn_types::{ModelManifest, OcrConfig, OcrModels, OcrOutput, OcrTimings, Rect, TextLine};

pub use detector::{Detector, ProbMap};
pub use image::RgbImage;
pub use quant::{InputLut, Quant};
pub use recognizer::{Bucket, Logits, ModelPool, PreviousFrame, Recognizer};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Runtime(#[from] leafnn_rt::Error),
    #[error("unsupported model: {0}")]
    Model(String),
    #[error("a {width}x{height} RGB image needs {} bytes, got {bytes}", width * height * 3)]
    Image {
        width: usize,
        height: usize,
        bytes: usize,
    },
    #[error("region {region:?} is empty or not inside the {width}x{height} image")]
    Region {
        region: Rect,
        width: usize,
        height: usize,
    },
    #[error("reading {path}: {source}")]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("model manifest {path}: {source}")]
    Manifest {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("an OCR thread stopped unexpectedly")]
    Worker,
}

pub struct Ocr {
    /// By input size, smallest first.
    pub detectors: Vec<Detector>,
    pub recognizer: Recognizer,
    pub config: OcrConfig,
    /// The last frame and its lines, kept when `config.reuse` is set.
    pub previous: Option<PreviousFrame>,
}

impl Ocr {
    /// Loads the models, each with the manifest its recipe wrote next to it
    /// (`<model>.json`). The dictionary is a PaddleOCR character list, one
    /// entry per line; the CTC blank is prepended and a space appended, as
    /// in models trained with `use_space_char`.
    pub fn load(runtime: &Runtime, models: &OcrModels, config: OcrConfig) -> Result<Self, Error> {
        let read = |path: &PathBuf| {
            std::fs::read(path).map_err(|source| Error::Read {
                path: path.clone(),
                source,
            })
        };
        let manifest = |model: &PathBuf| -> Result<ModelManifest, Error> {
            let path = model.with_extension("json");
            serde_json::from_slice(&read(&path)?).map_err(|source| Error::Manifest { path, source })
        };
        let dictionary = String::from_utf8_lossy(&read(&models.dict)?).into_owned();
        let chars = std::iter::once(String::new())
            .chain(dictionary.lines().map(str::to_owned))
            .chain(std::iter::once(" ".to_owned()))
            .collect();
        let mut detectors = Vec::new();
        for path in &models.det {
            detectors.push(Detector::new(runtime.load(read(path)?)?, &manifest(path)?)?);
        }
        if detectors.is_empty() {
            return Err(Error::Model("no detector model".to_owned()));
        }
        detectors.sort_by_key(|d| d.width * d.height);
        let mut recognizers = Vec::new();
        for path in &models.rec {
            let (bytes, manifest) = (read(path)?, manifest(path)?);
            for _ in 0..models.rec_instances.max(1) {
                recognizers.push((runtime.load(bytes.clone())?, manifest.clone()));
            }
        }
        let recognizer = Recognizer::new(recognizers, chars)?;
        if let Some(calibrated) = recognizer
            .calibration_gap
            .filter(|&gap| gap != config.pack_gap)
        {
            tracing::warn!(
                calibrated,
                configured = config.pack_gap,
                "the recognizer was calibrated with a different gap between packed lines"
            );
        }
        tracing::info!(
            detectors = ?detectors.iter().map(|d| format!("{}x{}", d.width, d.height)).collect::<Vec<_>>(),
            recognizers = ?recognizer.pool.buckets.iter().map(|b| b.width).collect::<Vec<_>>(),
            "loaded OCR models"
        );
        Ok(Self {
            detectors,
            recognizer,
            config,
            previous: None,
        })
    }

    /// The detector a `width` x `height` image goes to: the smallest that
    /// holds it at its own size, or else the one that scales it down least.
    pub fn detector_for(&self, width: usize, height: usize) -> &Detector {
        &self.detectors[pick_detector(&input_sizes(&self.detectors), width, height)]
    }

    /// Text lines of the `region` of a frame, in frame coordinates, top to
    /// bottom by where each box starts. The region is read as an image of
    /// its own: its detector is picked by its size, and text it cuts through
    /// is read as far as it shows.
    pub fn recognize_region(&mut self, image: &RgbImage, region: Rect) -> Result<OcrOutput, Error> {
        let mut output = self.recognize(&image.crop(region)?)?;
        for point in output
            .lines
            .iter_mut()
            .flat_map(|line| &mut line.quad.points)
        {
            point.x += region.x0 as f32;
            point.y += region.y0 as f32;
        }
        Ok(output)
    }

    /// Text lines of a frame, top to bottom by where each box starts.
    pub fn recognize(&mut self, image: &RgbImage) -> Result<OcrOutput, Error> {
        let mut timings = OcrTimings::default();
        if let Some(previous) = self
            .previous
            .as_ref()
            .filter(|p| self.config.reuse && p.image == *image)
        {
            timings.rec_reused = previous.lines.len();
            return Ok(OcrOutput {
                lines: previous.lines.clone(),
                timings,
            });
        }
        let Self {
            detectors,
            recognizer,
            config,
            previous,
        } = self;
        let picked = pick_detector(&input_sizes(detectors), image.width, image.height);
        let detector = &mut detectors[picked];
        let map = detector.detect(image, config, &mut timings)?;
        let (sender, receiver) = mpsc::channel();
        let previous_frame = previous.as_ref().filter(|_| config.reuse);
        let (quads, texts) = std::thread::scope(|scope| {
            let db = scope.spawn(|| {
                let start = Instant::now();
                let mut quads = Vec::new();
                map.boxes(config, |quad| {
                    quads.push(quad);
                    // The recognizer stops listening only when it failed.
                    let _ = sender.send(quad);
                });
                drop(sender);
                (quads, start.elapsed())
            });
            let texts = recognizer.recognize(image, receiver, previous_frame, config, &mut timings);
            let quads = db.join().map(|(quads, elapsed)| {
                timings.db_ms += elapsed.as_secs_f64() * 1e3;
                quads
            });
            (quads, texts)
        });
        let (quads, texts) = (quads.map_err(|_| Error::Worker)?, texts?);
        let lines: Vec<TextLine> = quads
            .into_iter()
            .zip(texts)
            .map(|(quad, text)| TextLine { quad, text })
            .collect();
        if config.reuse {
            *previous = Some(PreviousFrame {
                image: image.clone(),
                lines: lines.clone(),
            });
        }
        Ok(OcrOutput { lines, timings })
    }
}

fn input_sizes(detectors: &[Detector]) -> Vec<(usize, usize)> {
    detectors.iter().map(|d| (d.width, d.height)).collect()
}

/// Index into `sizes`, the (width, height) of each detector's input (smallest
/// first), of the one for a `width` x `height` image; see
/// [`Ocr::detector_for`].
fn pick_detector(sizes: &[(usize, usize)], width: usize, height: usize) -> usize {
    sizes
        .iter()
        .position(|&(w, h)| width <= w && height <= h)
        .unwrap_or_else(|| {
            let scale =
                |(w, h): (usize, usize)| (w as f32 / width as f32).min(h as f32 / height as f32);
            // On a tie the later, larger detector wins.
            (0..sizes.len())
                .max_by(|&a, &b| scale(sizes[a]).total_cmp(&scale(sizes[b])))
                .unwrap_or(0)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ABC: [(usize, usize); 3] = [(640, 640), (1440, 832), (1920, 1088)];

    #[test]
    fn picks_the_smallest_detector_that_holds_the_image() {
        assert_eq!(pick_detector(&ABC, 600, 400), 0);
        assert_eq!(pick_detector(&ABC, 640, 640), 0);
        assert_eq!(pick_detector(&ABC, 900, 200), 1);
        assert_eq!(pick_detector(&ABC, 1920, 1080), 2);
    }

    #[test]
    fn scales_an_image_none_holds_into_the_one_that_shrinks_it_least() {
        assert_eq!(pick_detector(&ABC, 2560, 1440), 2);
        assert_eq!(pick_detector(&ABC[..2], 1920, 1080), 1);
        assert_eq!(pick_detector(&ABC[..2], 300, 2000), 1);
        assert_eq!(pick_detector(&ABC[..1], 1920, 1080), 0);
    }

    #[test]
    fn crops_a_region() -> Result<(), Error> {
        let data = (0..4 * 3 * 3).map(|v| v as u8).collect();
        let image = RgbImage::new(4, 3, data)?;
        let crop = image.crop(Rect {
            x0: 1,
            y0: 1,
            x1: 3,
            y1: 3,
        })?;
        assert_eq!((crop.width, crop.height), (2, 2));
        assert_eq!(crop.data, [15, 16, 17, 18, 19, 20, 27, 28, 29, 30, 31, 32]);
        assert!(
            image
                .crop(Rect {
                    x0: 2,
                    y0: 0,
                    x1: 5,
                    y1: 1
                })
                .is_err()
        );
        assert!(
            image
                .crop(Rect {
                    x0: 1,
                    y0: 1,
                    x1: 1,
                    y1: 2
                })
                .is_err()
        );
        Ok(())
    }
}
