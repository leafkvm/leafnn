use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use color_eyre::eyre::{Context, Result, eyre};
use leafnn_rt::{Container, LoadedModel, Runtime};

/// Show a model's inputs, outputs, operators and memory use (no NPU needed).
#[derive(clap::Args)]
pub struct InfoCommand {
    /// Model file (.rknn).
    model: PathBuf,
}

/// Time full runs of a model on the NPU.
#[derive(clap::Args)]
pub struct BenchCommand {
    /// Model file (.rknn).
    model: PathBuf,
    /// Runs; the first is not counted.
    #[arg(long, default_value_t = 20)]
    runs: usize,
}

/// Time every operator of a model on the NPU, each submitted on its own.
#[derive(clap::Args)]
pub struct ProfileCommand {
    /// Model file (.rknn).
    model: PathBuf,
    /// Runs per operator; the median is reported.
    #[arg(long, default_value_t = 5)]
    runs: usize,
}

impl InfoCommand {
    pub fn run(self) -> Result<()> {
        let bytes = std::fs::read(&self.model)
            .wrap_err_with(|| format!("reading {}", self.model.display()))?;
        let container = Container::parse(bytes)?;
        let metadata = container.metadata()?;
        let header = &container.model_header;
        println!(
            "target {} | platform {} | compiler {} | from {}",
            metadata.target.as_deref().unwrap_or("?"),
            metadata.platform.as_deref().unwrap_or("?"),
            metadata.compiler.as_deref().unwrap_or("?"),
            metadata.source_format.as_deref().unwrap_or("?"),
        );
        let allocation = [
            header.regcmd_size,
            header.misc_size,
            header.weight_size,
            header.internal_size,
        ]
        .iter()
        .map(|&size| size as u64)
        .sum::<u64>();
        println!(
            "{} tasks | weights {:.2} MiB | scratch {:.2} MiB | NPU allocation {:.2} MiB",
            header.task_count,
            header.weight_size as f64 / 1048576.,
            header.internal_size as f64 / 1048576.,
            allocation as f64 / 1048576.,
        );
        for graph in &metadata.subgraphs {
            println!(
                "{} operators, {} tensors",
                graph.operators.len(),
                graph.tensors.len()
            );
            for (kind, indices) in [
                ("input", &graph.input_indices),
                ("output", &graph.output_indices),
            ] {
                for &index in indices.iter() {
                    let t = graph
                        .tensors
                        .get(index as usize)
                        .ok_or_else(|| eyre!("bad tensor index {index}"))?;
                    println!(
                        "{kind} {:?}: {:?} {:?} logical {:?} native {:?}, {} bytes, scale {:?} zero point {:?}",
                        t.name,
                        t.data_type,
                        t.format,
                        t.logical_shape,
                        t.physical_shape,
                        t.byte_size,
                        t.scales.first(),
                        t.zero_points.first(),
                    );
                }
            }
        }
        Ok(())
    }
}

impl BenchCommand {
    pub fn run(self) -> Result<()> {
        let (mut model, load_ms) = Loaded::model(&self.model)?;
        println!("loaded in {load_ms:.1} ms");
        // Per run: input write, submission wall time, NPU time, output read.
        let mut rows: Vec<[f64; 4]> = Vec::new();
        for run in 0..self.runs.max(2) {
            let t0 = Instant::now();
            // Any pattern: the contents do not change the NPU time.
            model.write_input(0, |input| {
                for (i, byte) in input.iter_mut().enumerate() {
                    *byte = (i as u8).wrapping_mul(31);
                }
            })?;
            let t1 = Instant::now();
            model.run()?;
            let t2 = Instant::now();
            let checksum = model.read_output(0, |output| {
                output
                    .iter()
                    .step_by(64)
                    .fold(0u64, |sum, &b| sum.wrapping_add(b as u64))
            })?;
            let t3 = Instant::now();
            if run == 0 {
                println!("output checksum {checksum}");
                continue;
            }
            let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
            rows.push([
                ms(t0, t1),
                ms(t1, t2),
                model.hardware_ns as f64 / 1e6,
                ms(t2, t3),
            ]);
        }
        let median = |column: usize| {
            let mut values: Vec<f64> = rows.iter().map(|row| row[column]).collect();
            values.sort_by(f64::total_cmp);
            values[values.len() / 2]
        };
        println!(
            "median of {} runs: input {:.2} ms | submit {:.2} ms (NPU {:.2} ms) | output {:.2} ms",
            rows.len(),
            median(0),
            median(1),
            median(2),
            median(3)
        );
        Ok(())
    }
}

impl ProfileCommand {
    pub fn run(self) -> Result<()> {
        let (mut model, _) = Loaded::model(&self.model)?;
        // Run the whole model first, so every operator's inputs exist.
        model.run()?;
        model.run()?;
        let full_us = model.hardware_ns as f64 / 1e3;
        println!(
            "{:>4} {:<22} {:>5} {:>9} {:>9} {:>9} {:>9} {:>7}  output",
            "#", "type", "tasks", "npu_us", "in_KiB", "w_KiB", "out_KiB", "GB/s"
        );
        let (mut total, mut by_type) = (0., BTreeMap::<String, (f64, usize)>::new());
        for (index, op) in model.operators.clone().iter().enumerate() {
            if op.task_count == 0 {
                continue;
            }
            let mut times = Vec::new();
            for _ in 0..self.runs.max(1) {
                model.run_tasks(op.task_start, op.task_count)?;
                times.push(model.hardware_ns as f64 / 1e3);
            }
            times.sort_by(f64::total_cmp);
            let us = times[times.len() / 2];
            total += us;
            let entry = by_type.entry(op.op_type.clone()).or_default();
            entry.0 += us;
            entry.1 += 1;
            let bytes = (op.input_bytes + op.weight_bytes + op.output_bytes) as f64;
            println!(
                "{index:>4} {:<22} {:>5} {us:>9.1} {:>9.1} {:>9.1} {:>9.1} {:>7.2}  {:?} {:?} {}",
                op.op_type,
                op.task_count,
                op.input_bytes as f64 / 1024.,
                op.weight_bytes as f64 / 1024.,
                op.output_bytes as f64 / 1024.,
                bytes / (us * 1e3),
                op.output_shape,
                op.output_type,
                op.name,
            );
        }
        println!("operators {total:.1} us, whole model {full_us:.1} us");
        let mut types: Vec<_> = by_type.into_iter().collect();
        types.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        for (op_type, (us, count)) in types {
            println!(
                "  {op_type:<24} {count:>4} ops {us:>10.1} us {:>5.1}%",
                us / total * 100.
            );
        }
        Ok(())
    }
}

/// Model loading shared by the commands that run one.
struct Loaded;

impl Loaded {
    /// Loads a model and returns it with the load time in milliseconds.
    fn model(path: &PathBuf) -> Result<(LoadedModel, f64)> {
        let bytes = std::fs::read(path).wrap_err_with(|| format!("reading {}", path.display()))?;
        let start = Instant::now();
        let model = Runtime::open()?.load(bytes)?;
        Ok((model, start.elapsed().as_secs_f64() * 1e3))
    }
}
