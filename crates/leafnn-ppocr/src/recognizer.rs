use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Mutex;
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use leafnn_rt::LoadedModel;
use leafnn_types::{ModelKind, ModelManifest, OcrConfig, OcrTimings, Quad, Rect, TextLine};

use crate::Error;
use crate::image::RgbImage;
use crate::quant::{InputLut, Quant};

/// The PP-OCR text recognizer (SVTR with CTC). Models of several input
/// widths may be loaded; text lines are packed side by side into an input,
/// which then runs on the narrowest model that holds it.
pub struct Recognizer {
    pub pool: ModelPool,
    pub lut: InputLut,
    /// Input height every line is resampled to.
    pub height: usize,
    /// Input columns per output time step.
    pub step: usize,
    /// Class labels; 0 is the CTC blank.
    pub chars: Vec<String>,
    /// Gap between packed lines that the models were calibrated with.
    pub calibration_gap: Option<usize>,
    /// Text of lines seen before, by a hash of their resampled pixels.
    pub memory: BTreeMap<u64, String>,
}

/// Loaded recognizer instances by input width, narrowest first.
pub struct ModelPool {
    pub buckets: Vec<Bucket>,
}

pub struct Bucket {
    pub width: usize,
    pub logits: Logits,
    /// Instances not running; while one is decoded the next can run.
    pub idle: Vec<LoadedModel>,
}

/// Shape of an INT8 NC1HWC2 `[1, C1, 1, steps, 16]` logits output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Logits {
    pub steps: usize,
    pub classes: usize,
}

/// The previous frame and what was read in it.
#[derive(Clone, Debug, Default)]
pub struct PreviousFrame {
    pub image: RgbImage,
    pub lines: Vec<TextLine>,
}

/// A text line resampled to the recognizer height.
struct Line {
    image: RgbImage,
}

/// Part of a line, at most as wide as the widest model, in native encoding.
struct Piece {
    index: usize,
    count: usize,
    width: usize,
    /// Whether the cut after it fell in a gap wide enough to be a space.
    space: bool,
    native: Vec<u8>,
}

/// What a worker made of one box.
enum Prepared {
    Pieces {
        quad: usize,
        hash: u64,
        pieces: Vec<Piece>,
    },
    Known {
        quad: usize,
        text: String,
    },
}

/// Where a piece sits in a packed input.
#[derive(Clone, Copy)]
struct Item {
    quad: usize,
    index: usize,
    count: usize,
    x0: usize,
    width: usize,
    space: bool,
}

/// A packed input being filled left to right.
struct Bin {
    canvas: Vec<u8>,
    /// Canvas width: that of the widest model.
    width: usize,
    /// Where the next piece goes.
    x: usize,
    /// End of the last piece.
    end: usize,
    items: Vec<Item>,
}

/// Bins being filled; a piece goes into the first with room.
struct Packer {
    open: Vec<Bin>,
    width: usize,
    height: usize,
    step: usize,
    gap: usize,
    capacity: usize,
    pad: [u8; 3],
}

/// A finished NPU run waiting to be decoded.
struct Ran {
    bucket: usize,
    logits: Logits,
    used_steps: usize,
    items: Vec<Item>,
    model: LoadedModel,
}

enum Decoded {
    Ran(Box<Ran>),
    Known { quad: usize, text: String },
}

/// Pieces of text per box, joined once every piece is decoded.
#[derive(Default)]
struct LineTexts {
    parts: Vec<Vec<(String, bool)>>,
}

impl Recognizer {
    /// `models` holds one or more instances per input width, in any order,
    /// each with its manifest. `chars` are the class labels, 0 being the CTC
    /// blank.
    pub fn new(
        models: Vec<(LoadedModel, ModelManifest)>,
        chars: Vec<String>,
    ) -> Result<Self, Error> {
        let mut buckets: Vec<Bucket> = Vec::new();
        let mut shared: Option<(InputLut, usize, usize, Option<usize>)> = None;
        for (model, manifest) in models {
            if manifest.kind != ModelKind::TextRecognizer {
                return Err(Error::Model(format!(
                    "expected a text recognizer, got a {:?}",
                    manifest.kind
                )));
            }
            let (Some(input), Some(output)) = (model.inputs.first(), model.outputs.first()) else {
                return Err(Error::Model(
                    "recognizer needs one input and one output".into(),
                ));
            };
            let [1, 3, h, w] = input.logical_shape[..] else {
                return Err(Error::Model(format!(
                    "recognizer input shape {:?}",
                    input.logical_shape
                )));
            };
            if input.physical_shape != [1, 1, h, w, 3] {
                return Err(Error::Model(format!(
                    "recognizer native input {:?}",
                    input.physical_shape
                )));
            }
            // Only INT8 logits are supported.
            Quant::of(output)?;
            let classes = output.logical_shape.get(1).copied().unwrap_or(0) as usize;
            let [1, c1, 1, steps, 16] = output.physical_shape[..] else {
                return Err(Error::Model(format!(
                    "recognizer native output {:?}",
                    output.physical_shape
                )));
            };
            let (width, steps) = (w as usize, steps as usize);
            if classes == 0
                || classes > c1 as usize * 16
                || output.byte_size < c1 as usize * steps * 16
                || width % steps != 0
            {
                return Err(Error::Model(format!(
                    "recognizer output {:?} (native {:?}) for input width {width}",
                    output.logical_shape, output.physical_shape
                )));
            }
            if classes != chars.len() {
                return Err(Error::Model(format!(
                    "recognizer has {classes} classes, the dictionary {} (with blank and space)",
                    chars.len()
                )));
            }
            let lut = InputLut::new(Quant::of(input)?, &manifest.input);
            let this = (lut, h as usize, width / steps, manifest.pack_gap);
            if shared.as_ref().is_some_and(|first| *first != this) {
                return Err(Error::Model(
                    "recognizers differ in input encoding, height, step or calibration gap".into(),
                ));
            }
            shared = Some(this);
            match buckets.iter_mut().find(|bucket| bucket.width == width) {
                Some(bucket) => bucket.idle.push(model),
                None => buckets.push(Bucket {
                    width,
                    logits: Logits { steps, classes },
                    idle: vec![model],
                }),
            }
        }
        let Some((lut, height, step, calibration_gap)) = shared else {
            return Err(Error::Model("no recognizer model".into()));
        };
        buckets.sort_by_key(|bucket| bucket.width);
        Ok(Self {
            pool: ModelPool { buckets },
            lut,
            height,
            step,
            chars,
            calibration_gap,
            memory: BTreeMap::new(),
        })
    }

    /// Text of every box received, in arrival order. Recognition starts with
    /// the first box: `config.threads` workers resample and split lines, this
    /// thread packs and runs them, and a decoder thread reads the results.
    pub fn recognize(
        &mut self,
        image: &RgbImage,
        quads: Receiver<Quad>,
        previous: Option<&PreviousFrame>,
        config: &OcrConfig,
        timings: &mut OcrTimings,
    ) -> Result<Vec<String>, Error> {
        let start = Instant::now();
        let max_width = self.pool.buckets.last().map_or(0, |bucket| bucket.width);
        let Self {
            pool,
            lut,
            height,
            step,
            chars,
            memory,
            ..
        } = &mut *self;
        let (lut, height, step, chars, memory) = (&*lut, *height, *step, &*chars, &*memory);
        let source = Mutex::new((quads, 0usize));
        let (outcome, hashes) = std::thread::scope(|scope| {
            let (prepared_tx, prepared_rx) = mpsc::sync_channel::<Prepared>(64);
            let (decoded_tx, decoded_rx) = mpsc::channel::<Decoded>();
            let (returned_tx, returned_rx) = mpsc::channel::<(usize, LoadedModel)>();
            let workers: Vec<_> = (0..config.threads.max(1))
                .map(|_| {
                    let (prepared_tx, source) = (prepared_tx.clone(), &source);
                    scope.spawn(move || {
                        let mut busy = Duration::ZERO;
                        loop {
                            let (quad, corners) = {
                                let Ok(mut source) = source.lock() else { break };
                                let Ok(corners) = source.0.recv() else { break };
                                source.1 += 1;
                                (source.1 - 1, corners)
                            };
                            let begun = Instant::now();
                            let known = previous.and_then(|p| {
                                p.lookup(image, corners.bounds(image.width, image.height), config)
                            });
                            let prepared = match known {
                                Some(text) => Prepared::Known {
                                    quad,
                                    text: text.to_owned(),
                                },
                                None => {
                                    let line = Line::new(image, corners, height, config);
                                    let mut hasher = DefaultHasher::new();
                                    (line.image.width, &line.image.data).hash(&mut hasher);
                                    let hash = hasher.finish();
                                    match memory.get(&hash).filter(|_| config.reuse) {
                                        Some(text) => Prepared::Known {
                                            quad,
                                            text: text.clone(),
                                        },
                                        None => Prepared::Pieces {
                                            quad,
                                            hash,
                                            pieces: line.pieces(max_width, lut, config),
                                        },
                                    }
                                }
                            };
                            busy += begun.elapsed();
                            if prepared_tx.send(prepared).is_err() {
                                break;
                            }
                        }
                        busy
                    })
                })
                .collect();
            drop(prepared_tx);
            let decoder = scope.spawn(move || {
                let mut texts = LineTexts::default();
                let (mut busy, mut failure) = (Duration::ZERO, None);
                for message in decoded_rx {
                    let begun = Instant::now();
                    match message {
                        Decoded::Known { quad, text } => texts.set(quad, 0, 1, text, false),
                        Decoded::Ran(ran) => {
                            let classes = ran
                                .model
                                .read_output(0, |data| ran.logits.argmax(data, ran.used_steps));
                            match classes {
                                Ok(Some(classes)) => {
                                    for item in &ran.items {
                                        let first = item.x0 / step;
                                        let last = (item.x0 + item.width)
                                            .div_ceil(step)
                                            .min(classes.len());
                                        let mut text = String::new();
                                        let mut prev = 0;
                                        for &class in classes.get(first..last).unwrap_or_default() {
                                            if class != 0 && class != prev {
                                                text.push_str(
                                                    chars.get(class).map_or("", String::as_str),
                                                );
                                            }
                                            prev = class;
                                        }
                                        texts.set(
                                            item.quad,
                                            item.index,
                                            item.count,
                                            text.trim().to_owned(),
                                            item.space,
                                        );
                                    }
                                }
                                Ok(None) => {
                                    failure =
                                        Some(Error::Model("recognizer output too small".into()))
                                }
                                Err(error) => failure = Some(error.into()),
                            }
                            // Even after a failure, so the model is not lost.
                            let _ = returned_tx.send((ran.bucket, ran.model));
                        }
                    }
                    busy += begun.elapsed();
                }
                (texts, busy, failure)
            });

            // Pack in box order, whatever order the workers finish in, so the
            // result does not depend on thread timing.
            let mut packer = Packer {
                open: Vec::new(),
                width: max_width,
                height,
                step,
                gap: config.pack_gap,
                capacity: config.open_bins.max(1),
                pad: lut.pad,
            };
            let mut hashes = BTreeMap::new();
            let packing = || -> Result<(), Error> {
                let mut waiting = BTreeMap::new();
                let mut next = 0;
                for prepared in prepared_rx {
                    let quad = match &prepared {
                        Prepared::Pieces { quad, .. } | Prepared::Known { quad, .. } => *quad,
                    };
                    waiting.insert(quad, prepared);
                    while let Some(prepared) = waiting.remove(&next) {
                        next += 1;
                        match prepared {
                            Prepared::Known { quad, text } => {
                                timings.rec_reused += 1;
                                decoded_tx
                                    .send(Decoded::Known { quad, text })
                                    .map_err(|_| Error::Worker)?;
                            }
                            Prepared::Pieces { quad, hash, pieces } => {
                                hashes.insert(quad, hash);
                                for piece in pieces {
                                    timings.rec_content_columns += piece.width;
                                    for bin in packer.place(quad, piece) {
                                        let ran = pool.run(bin, &returned_rx, timings)?;
                                        decoded_tx
                                            .send(Decoded::Ran(Box::new(ran)))
                                            .map_err(|_| Error::Worker)?;
                                    }
                                }
                            }
                        }
                    }
                }
                if !waiting.is_empty() {
                    return Err(Error::Worker);
                }
                for bin in std::mem::take(&mut packer.open) {
                    let ran = pool.run(bin, &returned_rx, timings)?;
                    decoded_tx
                        .send(Decoded::Ran(Box::new(ran)))
                        .map_err(|_| Error::Worker)?;
                }
                Ok(())
            };
            let mut packed = packing();
            drop(decoded_tx);
            let mut prep = Duration::ZERO;
            for worker in workers {
                match worker.join() {
                    Ok(busy) => prep += busy,
                    Err(_) => packed = Err(Error::Worker),
                }
            }
            let decoded = decoder.join();
            // Every model in flight has been returned once the decoder is done.
            pool.restore(returned_rx.try_iter());
            timings.rec_prep_ms += prep.as_secs_f64() * 1e3;
            let outcome = match decoded {
                Ok((texts, busy, failure)) => {
                    timings.rec_decode_ms += busy.as_secs_f64() * 1e3;
                    packed.and(failure.map_or(Ok(texts), Err))
                }
                Err(_) => Err(Error::Worker),
            };
            (outcome, hashes)
        });
        timings.rec_wall_ms += start.elapsed().as_secs_f64() * 1e3;
        let texts = outcome?.finish();
        if config.reuse {
            if memory.len() > config.reuse_capacity {
                self.memory.clear();
            }
            for (quad, hash) in hashes {
                if let Some(text) = texts.get(quad) {
                    self.memory.insert(hash, text.clone());
                }
            }
        }
        Ok(texts)
    }
}

impl ModelPool {
    /// Runs a packed input on the narrowest model that holds its content,
    /// waiting for an instance to come back from the decoder if none is idle.
    fn run(
        &mut self,
        bin: Bin,
        returned: &Receiver<(usize, LoadedModel)>,
        timings: &mut OcrTimings,
    ) -> Result<Ran, Error> {
        let last = self.buckets.len().saturating_sub(1);
        let index = self
            .buckets
            .iter()
            .position(|bucket| bucket.width >= bin.end)
            .unwrap_or(last);
        let mut model = loop {
            if let Some(model) = self
                .buckets
                .get_mut(index)
                .and_then(|bucket| bucket.idle.pop())
            {
                break model;
            }
            let (bucket, model) = returned.recv().map_err(|_| Error::Worker)?;
            self.restore([(bucket, model)]);
        };
        let Bucket { width, logits, .. } = self.buckets[index];
        let start = Instant::now();
        let rows = model.write_input(0, |input| {
            for (row, src) in input
                .chunks_exact_mut(width * 3)
                .zip(bin.canvas.chunks_exact(bin.width * 3))
            {
                row.copy_from_slice(&src[..width * 3]);
            }
        });
        let ran = rows.and_then(|()| model.run());
        if let Err(error) = ran {
            self.buckets[index].idle.push(model);
            return Err(error.into());
        }
        timings.rec_npu_ms += start.elapsed().as_secs_f64() * 1e3;
        timings.rec_npu_hw_ms += model.hardware_ns as f64 / 1e6;
        timings.rec_runs += 1;
        timings.rec_columns += width;
        Ok(Ran {
            bucket: index,
            logits,
            used_steps: bin.end.div_ceil(width / logits.steps).min(logits.steps),
            items: bin.items,
            model,
        })
    }

    /// Puts models back into their buckets.
    fn restore(&mut self, models: impl IntoIterator<Item = (usize, LoadedModel)>) {
        for (bucket, model) in models {
            if let Some(bucket) = self.buckets.get_mut(bucket) {
                bucket.idle.push(model);
            }
        }
    }
}

impl Logits {
    /// The class with the highest logit at each of the first `used` time
    /// steps (the lowest class on ties). Lanes past `classes` are layout
    /// padding and never chosen. Both passes read the output block by block,
    /// i.e. sequentially. `None` if the output is too small.
    pub fn argmax(self, data: &[u8], used: usize) -> Option<Vec<usize>> {
        let (full, tail) = (self.classes / 16, self.classes % 16);
        if used > self.steps || data.len() < self.classes.div_ceil(16) * self.steps * 16 {
            return None;
        }
        let blocks: Vec<&[u8]> = (0..full)
            .map(|b| &data[b * self.steps * 16..][..used * 16])
            .collect();
        let tail_block = &data[full * self.steps * 16..];
        // SAFETY: NEON is part of the aarch64 baseline; elsewhere the passes
        // are plain functions.
        #[allow(unused_unsafe)]
        let mut best = unsafe { block_max(&blocks, used) };
        for (t, best) in best.iter_mut().enumerate() {
            for &value in &tail_block[t * 16..t * 16 + tail] {
                *best = (*best).max(value as i8);
            }
        }
        // SAFETY: as above.
        #[allow(unused_unsafe)]
        let found = unsafe { block_find(&blocks, &best) };
        Some(
            found
                .into_iter()
                .enumerate()
                .map(|(t, found)| {
                    found
                        .or_else(|| {
                            let lanes = &tail_block[t * 16..t * 16 + tail];
                            lanes
                                .iter()
                                .position(|&v| v as i8 == best[t])
                                .map(|l| full * 16 + l)
                        })
                        .unwrap_or(0)
                })
                .collect(),
        )
    }
}

/// Per time step, the maximum over all full 16-class blocks
/// (`i8::MIN` without any).
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
fn block_max(blocks: &[&[u8]], used: usize) -> Vec<i8> {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut acc = vec![vdupq_n_s8(i8::MIN); used];
        for block in blocks {
            for (acc, lanes) in acc.iter_mut().zip(block.chunks_exact(16)) {
                // SAFETY: `lanes` is 16 bytes.
                *acc = vmaxq_s8(*acc, unsafe { vld1q_s8(lanes.as_ptr().cast()) });
            }
        }
        let mut best = Vec::with_capacity(used);
        for acc in acc {
            best.push(vmaxvq_s8(acc));
        }
        best
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut best = vec![i8::MIN; used];
        for block in blocks {
            for (best, lanes) in best.iter_mut().zip(block.chunks_exact(16)) {
                *best = lanes.iter().fold(*best, |m, &v| m.max(v as i8));
            }
        }
        best
    }
}

/// Per time step, the first class in the full blocks equal to `best`.
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
fn block_find(blocks: &[&[u8]], best: &[i8]) -> Vec<Option<usize>> {
    let mut found = vec![None; best.len()];
    let mut remaining = best.len();
    for (b, block) in blocks.iter().enumerate() {
        if remaining == 0 {
            break;
        }
        for ((found, lanes), &best) in found.iter_mut().zip(block.chunks_exact(16)).zip(best) {
            if found.is_some() {
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            let lane = {
                use std::arch::aarch64::*;
                // SAFETY: `lanes` is 16 bytes.
                let hit = vceqq_s8(unsafe { vld1q_s8(lanes.as_ptr().cast()) }, vdupq_n_s8(best));
                let mut hits = [0u8; 16];
                if vmaxvq_u8(hit) != 0 {
                    // SAFETY: `hits` is 16 bytes.
                    unsafe { vst1q_u8(hits.as_mut_ptr(), hit) };
                }
                hits.iter().position(|&h| h != 0)
            };
            #[cfg(not(target_arch = "aarch64"))]
            let lane = lanes.iter().position(|&v| v as i8 == best);
            if let Some(lane) = lane {
                *found = Some(b * 16 + lane);
                remaining -= 1;
            }
        }
    }
    found
}

impl PreviousFrame {
    /// Text of a previous line with nearly the same box (every edge within
    /// the reuse tolerance, so a box that gained or lost a word does not
    /// match) when all pixels under both boxes are unchanged.
    fn lookup(&self, image: &RgbImage, rect: Rect, config: &OcrConfig) -> Option<&str> {
        let tolerance = config
            .reuse_tolerance_px
            .max(((rect.y1 - rect.y0) as f32 * config.reuse_tolerance) as usize);
        let line = self.lines.iter().find(|line| {
            let old = line.quad.bounds(image.width, image.height);
            [
                (rect.x0, old.x0),
                (rect.y0, old.y0),
                (rect.x1, old.x1),
                (rect.y1, old.y1),
            ]
            .iter()
            .all(|&(a, b)| a.abs_diff(b) <= tolerance)
        })?;
        let old = line.quad.bounds(image.width, image.height);
        let union = Rect {
            x0: rect.x0.min(old.x0),
            y0: rect.y0.min(old.y0),
            x1: rect.x1.max(old.x1),
            y1: rect.y1.max(old.y1),
        };
        image
            .same_pixels(&self.image, union)
            .then_some(line.text.as_str())
    }
}

impl Line {
    /// Resamples a box to `height` rows, keeping its aspect ratio scaled by
    /// `config.squeeze`. Boxes much taller than wide are read as vertical
    /// text, rotated 90 degrees counter-clockwise.
    fn new(image: &RgbImage, quad: Quad, height: usize, config: &OcrConfig) -> Self {
        let mut corners = quad.points;
        if quad.height() >= config.vertical_ratio * quad.width().max(1.) {
            corners.rotate_left(1);
        }
        let rotated = Quad { points: corners };
        let width =
            (height as f32 * rotated.width() / rotated.height().max(1.) * config.squeeze).ceil();
        Self {
            image: image.sample_quad(corners, (width as usize).max(1), height),
        }
    }

    /// Splits the line into pieces at most `max_width` wide and encodes them
    /// natively. Cuts go in the middle of the widest low-contrast gap in the
    /// second half of each window, or at its faintest column if it has none.
    fn pieces(&self, max_width: usize, lut: &InputLut, config: &OcrConfig) -> Vec<Piece> {
        let RgbImage {
            width,
            height,
            ref data,
        } = self.image;
        let mut cuts = vec![(0, false)];
        if width > max_width {
            let contrast: Vec<u8> = (0..width)
                .map(|x| {
                    let (mut lo, mut hi) = ([255u8; 3], [0u8; 3]);
                    for y in 0..height {
                        let p = &data[(y * width + x) * 3..][..3];
                        for c in 0..3 {
                            lo[c] = lo[c].min(p[c]);
                            hi[c] = hi[c].max(p[c]);
                        }
                    }
                    (0..3).map(|c| hi[c] - lo[c]).max().unwrap_or(0)
                })
                .collect();
            let quiet = |x: usize| contrast[x] <= config.split_contrast;
            let mut start = 0;
            while width - start > max_width {
                let (lo, end) = (start + max_width / 2, start + max_width);
                let (mut best, mut x) = (None::<(usize, usize)>, lo);
                while x < end {
                    if !quiet(x) {
                        x += 1;
                        continue;
                    }
                    let first = x;
                    while x < end && quiet(x) {
                        x += 1;
                    }
                    if first > lo
                        && x < end
                        && best.is_none_or(|b| (x - first, (first + x) / 2) > b)
                    {
                        best = Some((x - first, (first + x) / 2));
                    }
                }
                let cut = match best {
                    Some((gap, cut)) => (cut, gap as f32 >= height as f32 * config.space_gap),
                    None => ((lo..end).min_by_key(|&x| contrast[x]).unwrap_or(lo), false),
                };
                start = cut.0;
                cuts.push(cut);
            }
        }
        cuts.push((width, false));
        let count = cuts.len() - 1;
        cuts.windows(2)
            .enumerate()
            .map(|(index, pair)| {
                let ((x0, _), (x1, space)) = (pair[0], pair[1]);
                let piece_width = x1 - x0;
                let mut native = vec![0u8; height * piece_width * 3];
                for (y, row) in native.chunks_exact_mut(piece_width * 3).enumerate() {
                    lut.convert(&data[(y * width + x0) * 3..(y * width + x1) * 3], row);
                }
                Piece {
                    index,
                    count,
                    width: piece_width,
                    space,
                    native,
                }
            })
            .collect()
    }
}

impl Packer {
    /// Places a piece in the first open bin with room, flushing the fullest
    /// bin when all are taken. Returns the bins ready to run: a bin also runs
    /// once less than half a line height of room is left.
    fn place(&mut self, quad: usize, piece: Piece) -> Vec<Bin> {
        let mut ready = Vec::new();
        let slot = match self
            .open
            .iter()
            .position(|bin| bin.x + piece.width <= self.width)
        {
            Some(slot) => slot,
            None => {
                if self.open.len() >= self.capacity {
                    let fullest = (0..self.open.len())
                        .max_by_key(|&i| self.open[i].x)
                        .unwrap_or(0);
                    ready.push(self.open.swap_remove(fullest));
                }
                let canvas = self.pad.repeat(self.height * self.width);
                self.open.push(Bin {
                    canvas,
                    width: self.width,
                    x: 0,
                    end: 0,
                    items: Vec::new(),
                });
                self.open.len() - 1
            }
        };
        let bin = &mut self.open[slot];
        let (row, piece_row) = (self.width * 3, piece.width * 3);
        for (dst, src) in bin
            .canvas
            .chunks_exact_mut(row)
            .zip(piece.native.chunks_exact(piece_row))
        {
            dst[bin.x * 3..][..piece_row].copy_from_slice(src);
        }
        bin.items.push(Item {
            quad,
            index: piece.index,
            count: piece.count,
            x0: bin.x,
            width: piece.width,
            space: piece.space,
        });
        bin.end = bin.x + piece.width;
        // Pieces start on time step boundaries, `gap` columns apart at least.
        bin.x = (bin.end + self.gap).div_ceil(self.step) * self.step;
        if self.width.saturating_sub(bin.x) < self.height / 2 {
            ready.push(self.open.swap_remove(slot));
        }
        ready
    }
}

impl LineTexts {
    fn set(&mut self, quad: usize, index: usize, count: usize, text: String, space: bool) {
        if self.parts.len() <= quad {
            self.parts.resize(quad + 1, Vec::new());
        }
        let parts = &mut self.parts[quad];
        if parts.len() < count {
            parts.resize(count, (String::new(), false));
        }
        parts[index] = (text, space);
    }

    fn finish(self) -> Vec<String> {
        self.parts
            .into_iter()
            .map(|parts| {
                let mut line = String::new();
                for (text, space) in parts {
                    line.push_str(&text);
                    if space {
                        line.push(' ');
                    }
                }
                line.trim().to_owned()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_picks_first_maximum_and_skips_padding() -> Result<(), String> {
        // 20 classes over two blocks (the second has 4 real lanes), 3 steps.
        let logits = Logits {
            steps: 3,
            classes: 20,
        };
        let mut data = vec![0u8; 2 * 3 * 16];
        let mut set = |class: usize, step: usize, value: i8| {
            data[((class / 16) * 3 + step) * 16 + class % 16] = value as u8;
        };
        set(5, 0, 9);
        set(7, 0, 9);
        set(17, 1, 3);
        set(25, 1, 100); // Padding lane of class 25: ignored.
        set(2, 2, -1);
        let classes = logits.argmax(&data, 3).ok_or("output too small")?;
        // Step 2: all zero except class 2, so class 0 is the first maximum.
        assert_eq!(classes, [5, 17, 0]);
        assert!(logits.argmax(&data[1..], 3).is_none());
        Ok(())
    }
}
