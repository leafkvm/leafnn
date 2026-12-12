//! PP-OCR text detection and recognition on the RKNPU.
//!
//! The detector runs on the whole frame (scaled down to the model's input
//! size if larger). Boxes stream from DB post-processing straight into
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
use leafnn_types::{ModelManifest, OcrConfig, OcrModels, OcrOutput, OcrTimings, TextLine};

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
    pub detector: Detector,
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
        let detector = Detector::new(runtime.load(read(&models.det)?)?, &manifest(&models.det)?)?;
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
            detector = format!("{}x{}", detector.width, detector.height),
            recognizers = ?recognizer.pool.buckets.iter().map(|b| b.width).collect::<Vec<_>>(),
            "loaded OCR models"
        );
        Ok(Self {
            detector,
            recognizer,
            config,
            previous: None,
        })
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
            detector,
            recognizer,
            config,
            previous,
        } = self;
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
