//! Types shared by the leafnn crates and their users.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// A point in image pixel coordinates (x right, y down).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

impl Point {
    /// Z component of `(b - self) x (c - self)`. With y pointing down, it is
    /// positive when `c` lies clockwise of the ray from `self` to `b`.
    pub fn cross(self, b: Point, c: Point) -> f32 {
        (b.x - self.x) * (c.y - self.y) - (b.y - self.y) * (c.x - self.x)
    }

    pub fn distance(self, other: Point) -> f32 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)).sqrt()
    }
}

/// A text box: four corners, top-left first, clockwise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Quad {
    pub points: [Point; 4],
}

impl Quad {
    /// Length of the longer of the top and bottom edges.
    pub fn width(&self) -> f32 {
        let p = &self.points;
        p[0].distance(p[1]).max(p[3].distance(p[2]))
    }

    /// Length of the longer of the left and right edges.
    pub fn height(&self) -> f32 {
        let p = &self.points;
        p[0].distance(p[3]).max(p[1].distance(p[2]))
    }

    /// The smallest pixel rectangle covering the quad, clipped to a
    /// `width` x `height` image and at least one pixel in each direction.
    pub fn bounds(&self, width: usize, height: usize) -> Rect {
        let xs = self.points.map(|p| p.x);
        let ys = self.points.map(|p| p.y);
        let x0 = xs.iter().copied().fold(f32::MAX, f32::min).floor().max(0.) as usize;
        let y0 = ys.iter().copied().fold(f32::MAX, f32::min).floor().max(0.) as usize;
        let x1 = (xs.iter().copied().fold(f32::MIN, f32::max).ceil().max(0.) as usize).min(width);
        let y1 = (ys.iter().copied().fold(f32::MIN, f32::max).ceil().max(0.) as usize).min(height);
        Rect {
            x0,
            y0,
            x1: x1.max(x0 + 1),
            y1: y1.max(y0 + 1),
        }
    }
}

/// An axis-aligned pixel rectangle covering `x0..x1` and `y0..y1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rect {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

/// One recognized line of text.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TextLine {
    pub quad: Quad,
    pub text: String,
}

/// Text lines of one frame and where the time went.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OcrOutput {
    pub lines: Vec<TextLine>,
    pub timings: OcrTimings,
}

/// Where the time of one OCR call went. Stages that overlap (box finding,
/// line preparation, NPU runs and decoding) are reported separately, so they
/// do not add up to the wall time.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OcrTimings {
    pub det_resize_ms: f64,
    pub det_input_ms: f64,
    pub det_npu_ms: f64,
    pub det_output_ms: f64,
    pub db_ms: f64,
    /// CPU time of line preparation, summed over worker threads.
    pub rec_prep_ms: f64,
    /// Wall time of recognizer submissions, including the driver round trip.
    pub rec_npu_ms: f64,
    /// NPU time of recognizer submissions as the driver reports it.
    pub rec_npu_hw_ms: f64,
    pub rec_decode_ms: f64,
    /// Wall time of the whole recognition stage.
    pub rec_wall_ms: f64,
    pub rec_runs: usize,
    /// Input columns of all recognizer runs.
    pub rec_columns: usize,
    /// The columns holding text; the rest are gaps and padding.
    pub rec_content_columns: usize,
    /// Boxes answered from earlier calls without running the recognizer.
    pub rec_reused: usize,
}

/// What a model is and how to feed it. A model's recipe writes this next to
/// the `.rknn`, as `<model>.json`; fields it adds beyond these (such as
/// where the model came from) are ignored here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelManifest {
    pub kind: ModelKind,
    pub input: ImageInput,
    /// For recognizers: pad columns between the text lines packed into one
    /// calibration input. Running with the same gap matches what the
    /// quantization saw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pack_gap: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    TextDetector,
    TextRecognizer,
}

/// How 8-bit pixels become a model's image input: `(value - mean) / std`
/// per model channel, with the channels in `order`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageInput {
    pub order: ChannelOrder,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Pixel value (in every channel) that pads the input.
    pub pad: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChannelOrder {
    Rgb,
    Bgr,
}

/// Model files of the OCR pipeline.
#[derive(clap::Args, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrModels {
    /// Detector models (.rknn), each with its manifest next to it (.json).
    /// An image goes to the smallest that holds it at its own size; one
    /// that none holds is scaled down to fit the one that shrinks it least.
    #[arg(long, required = true, value_delimiter = ',')]
    pub det: Vec<PathBuf>,
    /// Recognizer models (.rknn), one per input width, each with its
    /// manifest next to it (.json).
    #[arg(long, required = true, value_delimiter = ',')]
    pub rec: Vec<PathBuf>,
    /// Character dictionary of the recognizer, one entry per line.
    #[arg(long)]
    pub dict: PathBuf,
    /// Instances loaded per recognizer model; with two, one input is decoded
    /// while the next runs.
    #[arg(long, default_value_t = 2)]
    pub rec_instances: usize,
}

/// Tunables of the OCR pipeline.
#[derive(clap::Args, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrConfig {
    /// CPU threads for image conversion and text line preparation.
    #[arg(long, default_value_t = OcrConfig::default().threads)]
    pub threads: usize,
    /// Probability above which a detector pixel counts as text.
    #[arg(long, default_value_t = OcrConfig::default().text_threshold)]
    pub text_threshold: f32,
    /// Mean text probability a box needs to be kept.
    #[arg(long, default_value_t = OcrConfig::default().box_threshold)]
    pub box_threshold: f32,
    /// How far a box grows around its text kernel, relative to area / perimeter.
    #[arg(long, default_value_t = OcrConfig::default().unclip_ratio)]
    pub unclip_ratio: f32,
    /// Boxes with a shorter side (in detector pixels) are dropped.
    #[arg(long, default_value_t = OcrConfig::default().min_box_side)]
    pub min_box_side: f32,
    /// Horizontal scale of text lines before recognition; below 1 the
    /// recognizer sees fewer columns.
    #[arg(long, default_value_t = OcrConfig::default().squeeze)]
    pub squeeze: f32,
    /// Boxes at least this many times taller than wide are read as vertical
    /// text.
    #[arg(long, default_value_t = OcrConfig::default().vertical_ratio)]
    pub vertical_ratio: f32,
    /// Columns whose ink contrast is at most this may split a long line.
    #[arg(long, default_value_t = OcrConfig::default().split_contrast)]
    pub split_contrast: u8,
    /// A split gap at least this many line heights wide becomes a space.
    #[arg(long, default_value_t = OcrConfig::default().space_gap)]
    pub space_gap: f32,
    /// Pad columns between pieces packed into one recognizer input.
    #[arg(long, default_value_t = OcrConfig::default().pack_gap)]
    pub pack_gap: usize,
    /// Recognizer inputs filled at once; when a piece fits none, the fullest runs.
    #[arg(long, default_value_t = OcrConfig::default().open_bins)]
    pub open_bins: usize,
    /// Reuse the text of lines whose pixels did not change since the previous
    /// call, and of lines seen before.
    #[arg(long, default_value_t = OcrConfig::default().reuse)]
    pub reuse: bool,
    /// Lines remembered for reuse; the memory is cleared when it fills up.
    #[arg(long, default_value_t = OcrConfig::default().reuse_capacity)]
    pub reuse_capacity: usize,
    /// A box keeps the text of a previous box over unchanged pixels when every
    /// edge moved by at most this fraction of the box height...
    #[arg(long, default_value_t = OcrConfig::default().reuse_tolerance)]
    pub reuse_tolerance: f32,
    /// ...or by at most this many pixels.
    #[arg(long, default_value_t = OcrConfig::default().reuse_tolerance_px)]
    pub reuse_tolerance_px: usize,
}

impl Default for OcrConfig {
    fn default() -> Self {
        Self {
            threads: 4,
            text_threshold: 0.2,
            box_threshold: 0.45,
            unclip_ratio: 1.4,
            min_box_side: 3.,
            squeeze: 0.85,
            vertical_ratio: 1.5,
            split_contrast: 16,
            space_gap: 0.4,
            pack_gap: 8,
            open_bins: 4,
            reuse: false,
            reuse_capacity: 20000,
            reuse_tolerance: 0.2,
            reuse_tolerance_px: 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The manifest as a recipe writes it, extra fields included.
    #[test]
    fn parses_a_recipe_manifest() -> Result<(), serde_json::Error> {
        let manifest: ModelManifest = serde_json::from_str(
            r#"{
                "kind": "text_recognizer",
                "input": {"order": "bgr", "mean": [127.5, 127.5, 127.5], "std": [127.5, 127.5, 127.5], "pad": 128},
                "pack_gap": 8,
                "source": {"repo": "example/model", "revision": "0"}
            }"#,
        )?;
        assert_eq!(manifest.kind, ModelKind::TextRecognizer);
        assert_eq!(manifest.input.order, ChannelOrder::Bgr);
        assert_eq!(manifest.input.pad, 128);
        assert_eq!(manifest.pack_gap, Some(8));
        Ok(())
    }
}
