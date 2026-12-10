use std::path::PathBuf;
use std::time::Instant;

use color_eyre::eyre::{Context, Result, bail};
use leafnn_ppocr::{Ocr, RgbImage};
use leafnn_rt::Runtime;
use leafnn_types::{OcrConfig, OcrModels, OcrOutput};
use serde::{Deserialize, Serialize};

/// Read the text in PNG images.
#[derive(clap::Args)]
pub struct OcrCommand {
    #[command(flatten)]
    models: OcrModels,
    #[command(flatten)]
    config: OcrConfig,
    /// Runs per image, for timing; the output is that of the last run.
    #[arg(long, default_value_t = 1)]
    repeat: usize,
    /// Also write every image's lines and timings to this JSON file.
    #[arg(long)]
    json: Option<PathBuf>,
    /// PNG images.
    #[arg(required = true)]
    images: Vec<PathBuf>,
}

/// The result for one image in the JSON report.
#[derive(Serialize, Deserialize)]
struct ImageReport {
    image: PathBuf,
    /// Wall time of every run.
    wall_ms: Vec<f64>,
    output: OcrOutput,
}

impl OcrCommand {
    pub fn run(self) -> Result<()> {
        let runtime = Runtime::open()?;
        let start = Instant::now();
        let mut ocr = Ocr::load(&runtime, &self.models, self.config)?;
        eprintln!("loaded in {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
        let mut reports = Vec::new();
        for path in &self.images {
            let image = Self::read_png(path)?;
            let mut wall_ms = Vec::new();
            let mut output = OcrOutput::default();
            for _ in 0..self.repeat.max(1) {
                let start = Instant::now();
                output = ocr.recognize(&image)?;
                wall_ms.push(start.elapsed().as_secs_f64() * 1e3);
            }
            let t = &output.timings;
            eprintln!(
                "{}: {} lines in {:.1} ms (detection: resize {:.1}, input {:.1}, NPU {:.1}, output {:.1}, boxes {:.1} | recognition {:.1}: {} runs, NPU {:.1}, {} reused)",
                path.display(),
                output.lines.len(),
                wall_ms.last().copied().unwrap_or_default(),
                t.det_resize_ms,
                t.det_input_ms,
                t.det_npu_ms,
                t.det_output_ms,
                t.db_ms,
                t.rec_wall_ms,
                t.rec_runs,
                t.rec_npu_ms,
                t.rec_reused,
            );
            for line in output.lines.iter().filter(|line| !line.text.is_empty()) {
                println!("{}", line.text);
            }
            reports.push(ImageReport {
                image: path.clone(),
                wall_ms,
                output,
            });
        }
        if let Some(json) = &self.json {
            std::fs::write(json, serde_json::to_vec(&reports)?)
                .wrap_err_with(|| format!("writing {}", json.display()))?;
        }
        Ok(())
    }

    fn read_png(path: &PathBuf) -> Result<RgbImage> {
        let file =
            std::fs::File::open(path).wrap_err_with(|| format!("opening {}", path.display()))?;
        let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info()?;
        let Some(size) = reader.output_buffer_size() else {
            bail!("{}: image too large", path.display());
        };
        let mut buffer = vec![0; size];
        let info = reader.next_frame(&mut buffer)?;
        let (width, height) = (info.width as usize, info.height as usize);
        let pixels = &buffer[..info.buffer_size()];
        let rgb = match info.color_type.samples() {
            3 => pixels.to_vec(),
            4 => pixels
                .chunks_exact(4)
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect(),
            2 => pixels.chunks_exact(2).flat_map(|p| [p[0]; 3]).collect(),
            1 => pixels.iter().flat_map(|&v| [v; 3]).collect(),
            samples => bail!("{}: {samples} samples per pixel", path.display()),
        };
        Ok(RgbImage::new(width, height, rgb)?)
    }
}
