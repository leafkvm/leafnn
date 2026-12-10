use crate::driver::{Device, MemoryCreate, Submit};
use crate::metadata::{OperatorInfo, TensorBinding};
use crate::task::TaskDescriptor;
use crate::{Buffer, Container, Error};

/// The NPU device, from which models are loaded.
#[derive(Clone, Debug)]
pub struct Runtime {
    pub device: Device,
}

impl Runtime {
    pub fn open() -> Result<Self, Error> {
        Ok(Self {
            device: Device::open()?,
        })
    }

    /// Loads an RKNN v0x1004 model: copies its register commands, misc
    /// section and weights into one NPU allocation followed by the scratch
    /// memory, and relocates the task table to it.
    pub fn load(&self, bytes: Vec<u8>) -> Result<LoadedModel, Error> {
        let container = Container::parse(bytes)?;
        let metadata = container.metadata()?;
        let [graph] = metadata.subgraphs.as_slice() else {
            return Err(Error::Unsupported("execution needs exactly one subgraph"));
        };
        let task_count = container.model_header.task_count;
        let described = graph
            .operators
            .iter()
            .map(|operator| operator.task_counts.first().copied().unwrap_or(0))
            .try_fold(0u32, u32::checked_add)
            .ok_or(Error::SizeOverflow)?;
        if described != task_count {
            return Err(Error::Unsupported(
                "operator task counts differ from the task table",
            ));
        }
        let ping_pong = graph
            .operators
            .iter()
            .flat_map(|operator| &operator.task_flags)
            .all(|&flag| flag == 0);

        let sections = [
            container.regcmd.clone(),
            container.misc.clone(),
            container.weights.clone(),
        ];
        let scratch_offset = sections.iter().map(|section| section.len()).sum::<usize>();
        let scratch_size = container.model_header.internal_size as usize;
        let allocation_size = scratch_offset
            .checked_add(scratch_size)
            .ok_or(Error::SizeOverflow)?;

        let inputs = graph.bindings(&graph.input_indices, scratch_offset, scratch_size)?;
        let outputs = graph.bindings(&graph.output_indices, scratch_offset, scratch_size)?;
        let operators = graph.operator_infos();

        let mut tasks = self.device.allocate(
            container.tasks.len(),
            MemoryCreate::CACHEABLE | MemoryCreate::KERNEL_MAPPING,
        )?;
        let mut model = self
            .device
            .allocate(allocation_size, MemoryCreate::CACHEABLE)?;
        {
            let mut data = model.memory.write();
            let mut cursor = 0;
            for section in sections {
                let end = cursor + section.len();
                data[cursor..end].copy_from_slice(&container.bytes[section]);
                cursor = end;
            }
        }
        {
            let mut data = tasks.memory.write();
            data.copy_from_slice(&container.bytes[container.tasks.clone()]);
            TaskDescriptor::relocate_all(&mut data, task_count, model.dma_address)?;
        }
        tracing::debug!(
            task_count,
            allocation_size,
            inputs = inputs.len(),
            outputs = outputs.len(),
            "loaded RKNN model"
        );
        Ok(LoadedModel {
            inputs,
            outputs,
            operators,
            task_count,
            allocation_size,
            hardware_ns: 0,
            device: self.device.clone(),
            tasks,
            model,
            ping_pong,
        })
    }
}

/// A model ready to run. Tensors are accessed in place in the model
/// allocation; each access syncs only the tensor's own byte range.
#[derive(Debug)]
pub struct LoadedModel {
    pub inputs: Vec<TensorBinding>,
    pub outputs: Vec<TensorBinding>,
    pub operators: Vec<OperatorInfo>,
    pub task_count: u32,
    /// Bytes of the model allocation: commands, weights and scratch memory.
    pub allocation_size: usize,
    /// NPU time of the last submission as the driver reports it.
    pub hardware_ns: i64,
    device: Device,
    tasks: Buffer,
    model: Buffer,
    ping_pong: bool,
}

impl LoadedModel {
    /// Lets `fill` write input `index` in its native layout. The bytes are
    /// published to the NPU when `fill` returns. Write every byte the model
    /// reads: the previous contents are not synced back for reading.
    pub fn write_input<R>(
        &mut self,
        index: usize,
        fill: impl FnOnce(&mut [u8]) -> R,
    ) -> Result<R, Error> {
        let binding = self.inputs.get(index).ok_or(Error::NoTensor {
            kind: "input",
            index,
        })?;
        let range = binding.range(self.model.size)?;
        let mut access = self.model.memory.write_ranges([range]);
        let [data] = access.slices();
        Ok(fill(data))
    }

    /// Lets `read` see output `index` as the NPU wrote it in the last run.
    pub fn read_output<R>(&self, index: usize, read: impl FnOnce(&[u8]) -> R) -> Result<R, Error> {
        let binding = self.outputs.get(index).ok_or(Error::NoTensor {
            kind: "output",
            index,
        })?;
        let range = binding.range(self.model.size)?;
        let access = self.model.readback.read_ranges([range]);
        let [data] = access.slices();
        Ok(read(data))
    }

    pub fn run(&mut self) -> Result<(), Error> {
        self.run_tasks(0, self.task_count)
    }

    /// Submits `count` tasks from `start`, e.g. one operator's for profiling,
    /// and waits for them.
    pub fn run_tasks(&mut self, start: u32, count: u32) -> Result<(), Error> {
        let mut submit = Submit {
            flags: Submit::JOB_PC
                | if self.ping_pong {
                    Submit::JOB_PINGPONG
                } else {
                    0
                },
            timeout_ms: 6000,
            task_start: start,
            task_number: count,
            task_object_address: self.tasks.object_address,
            task_base_address: self.model.dma_address,
            ..Submit::default()
        };
        self.device.submit(&mut submit)?;
        self.hardware_ns = submit.hardware_elapsed_time;
        Ok(())
    }
}
