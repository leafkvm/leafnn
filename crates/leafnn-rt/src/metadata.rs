//! Graph and tensor metadata from the RKNN configuration FlatBuffer.

use std::ops::Range;

use bytemuck::Pod;

use crate::Error;

#[derive(Clone, Debug, PartialEq)]
pub struct ModelMetadata {
    pub schema_version: u32,
    pub target: Option<String>,
    pub compiler: Option<String>,
    pub platform: Option<String>,
    pub source_format: Option<String>,
    pub subgraphs: Vec<SubgraphMetadata>,
}

/// Tensors, operators and graph inputs/outputs of one subgraph.
#[derive(Clone, Debug, PartialEq)]
pub struct SubgraphMetadata {
    pub tensors: Vec<TensorMetadata>,
    pub operators: Vec<OperatorMetadata>,
    pub input_indices: Vec<u32>,
    pub output_indices: Vec<u32>,
}

/// One operator and the hardware tasks that execute it.
#[derive(Clone, Debug, PartialEq)]
pub struct OperatorMetadata {
    pub operator_type: Option<String>,
    pub name: Option<String>,
    pub execution_kind: u8,
    pub input_indices: Vec<u32>,
    pub output_indices: Vec<u32>,
    pub task_counts: Vec<u32>,
    pub task_flags: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorMetadata {
    pub name: String,
    pub data_type: TensorDataType,
    pub format: TensorFormat,
    pub role: TensorRole,
    /// Dimensions of the packed layout the NPU reads and writes.
    pub physical_shape: Vec<u32>,
    /// Dimensions before device-specific packing.
    pub logical_shape: Vec<u32>,
    /// Per-tensor or per-channel affine quantization.
    pub scales: Vec<f32>,
    pub zero_points: Vec<i32>,
    pub byte_size: u32,
    /// Offset in the scratch memory for inputs, outputs and internal tensors.
    pub data_offset: u32,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorDataType {
    BFloat16,
    Float32,
    Uint8,
    Int8,
    Uint16,
    Int16,
    Int32,
    Int64,
    Bool,
    Float16,
    Uint32,
    Int4,
    Unknown(u8),
}

impl From<u8> for TensorDataType {
    fn from(value: u8) -> Self {
        match value {
            0 => Self::BFloat16,
            1 => Self::Float32,
            2 => Self::Uint8,
            3 => Self::Int8,
            4 => Self::Uint16,
            5 => Self::Int16,
            6 => Self::Int32,
            7 => Self::Int64,
            9 => Self::Bool,
            10 => Self::Float16,
            12 => Self::Uint32,
            13 => Self::Int4,
            other => Self::Unknown(other),
        }
    }
}

/// Tensor layouts. 64 and 65 are Rockchip extensions beyond the public API.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorFormat {
    Undefined,
    Nhwc,
    Nchw,
    /// `[N, C1, H, W, C2]` with `C1 = ceil(C / C2)`.
    Nc1hwc2,
    PackedWeight,
    DeviceSpecific(u8),
}

impl From<u8> for TensorFormat {
    fn from(value: u8) -> Self {
        match value {
            0 => Self::Undefined,
            1 => Self::Nhwc,
            2 => Self::Nchw,
            64 => Self::Nc1hwc2,
            65 => Self::PackedWeight,
            other => Self::DeviceSpecific(other),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorRole {
    None,
    Input,
    Output,
    Internal,
    Weight,
    Shape,
    W4a16Weight,
    RegisterCommands,
    Tasks,
    Unknown(u8),
}

impl From<u8> for TensorRole {
    fn from(value: u8) -> Self {
        match value {
            0 => Self::None,
            1 => Self::Input,
            2 => Self::Output,
            3 => Self::Internal,
            4 => Self::Weight,
            5 => Self::Shape,
            8 => Self::W4a16Weight,
            9 => Self::RegisterCommands,
            10 => Self::Tasks,
            other => Self::Unknown(other),
        }
    }
}

impl TensorRole {
    pub fn is_weight(self) -> bool {
        matches!(self, Self::Weight | Self::W4a16Weight)
    }
}

/// A graph input or output and where it lives in the model allocation.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorBinding {
    pub name: String,
    pub data_type: TensorDataType,
    pub format: TensorFormat,
    pub physical_shape: Vec<u32>,
    pub logical_shape: Vec<u32>,
    pub scales: Vec<f32>,
    pub zero_points: Vec<i32>,
    pub byte_size: usize,
    /// Byte offset in the model allocation.
    pub offset: usize,
}

/// One graph operator and the contiguous task range that executes it.
#[derive(Clone, Debug, PartialEq)]
pub struct OperatorInfo {
    pub op_type: String,
    pub name: String,
    pub task_start: u32,
    pub task_count: u32,
    /// Bytes of the non-weight inputs.
    pub input_bytes: u64,
    pub weight_bytes: u64,
    pub output_bytes: u64,
    pub output_shape: Vec<u32>,
    pub output_type: Option<TensorDataType>,
}

impl SubgraphMetadata {
    /// Bindings of the tensors at `indices` (graph inputs or outputs), for a
    /// model allocation whose scratch memory of `scratch_size` bytes starts
    /// at `scratch_offset`.
    pub fn bindings(
        &self,
        indices: &[u32],
        scratch_offset: usize,
        scratch_size: usize,
    ) -> Result<Vec<TensorBinding>, Error> {
        indices
            .iter()
            .map(|&index| {
                let tensor = self
                    .tensors
                    .get(index as usize)
                    .ok_or(Error::Unsupported("graph I/O index out of range"))?;
                let start = tensor.data_offset as usize;
                let byte_size = tensor.byte_size as usize;
                if start
                    .checked_add(byte_size)
                    .is_none_or(|end| end > scratch_size)
                {
                    return Err(Error::Unsupported("graph I/O outside scratch memory"));
                }
                Ok(TensorBinding {
                    name: tensor.name.clone(),
                    data_type: tensor.data_type,
                    format: tensor.format,
                    physical_shape: tensor.physical_shape.clone(),
                    logical_shape: tensor.logical_shape.clone(),
                    scales: tensor.scales.clone(),
                    zero_points: tensor.zero_points.clone(),
                    byte_size,
                    offset: scratch_offset + start,
                })
            })
            .collect()
    }

    /// Every operator with its task range and traffic.
    pub fn operator_infos(&self) -> Vec<OperatorInfo> {
        let bytes = |indices: &[u32], weights: bool| -> u64 {
            indices
                .iter()
                .filter_map(|&index| self.tensors.get(index as usize))
                .filter(|tensor| tensor.role.is_weight() == weights)
                .map(|tensor| tensor.byte_size as u64)
                .sum()
        };
        let mut task_start = 0;
        self.operators
            .iter()
            .map(|operator| {
                let task_count = operator.task_counts.first().copied().unwrap_or(0);
                let output = operator
                    .output_indices
                    .first()
                    .and_then(|&i| self.tensors.get(i as usize));
                let info = OperatorInfo {
                    op_type: operator.operator_type.clone().unwrap_or_default(),
                    name: operator.name.clone().unwrap_or_default(),
                    task_start,
                    task_count,
                    input_bytes: bytes(&operator.input_indices, false),
                    weight_bytes: bytes(&operator.input_indices, true),
                    output_bytes: bytes(&operator.output_indices, false),
                    output_shape: output.map(|t| t.logical_shape.clone()).unwrap_or_default(),
                    output_type: output.map(|t| t.data_type),
                };
                task_start += task_count;
                info
            })
            .collect()
    }
}

impl TensorBinding {
    /// The tensor's byte range, checked against an allocation of
    /// `allocation` bytes (bindings are public and may have been edited).
    pub fn range(&self, allocation: usize) -> Result<Range<usize>, Error> {
        let end = self
            .offset
            .checked_add(self.byte_size)
            .ok_or(Error::SizeOverflow)?;
        if end > allocation {
            return Err(Error::TensorOutOfRange {
                name: self.name.clone(),
                offset: self.offset,
                size: self.byte_size,
            });
        }
        Ok(self.offset..end)
    }
}

impl ModelMetadata {
    pub fn parse(config: &[u8]) -> Result<Self, Error> {
        if config.get(4..8) != Some(b"RKNN".as_slice()) {
            return Err(Error::Malformed("wrong file identifier"));
        }
        let root = FlatTable::new(config, read::<u32>(config, 0)? as usize)?;
        let mut subgraphs = Vec::new();
        for subgraph in root.tables(config, 2)? {
            let mut tensors = Vec::new();
            for tensor in subgraph.tables(config, 0)? {
                tensors.push(TensorMetadata {
                    name: tensor.string(config, 5)?.unwrap_or_default(),
                    data_type: tensor.scalar(config, 0, 0u8)?.into(),
                    format: tensor.scalar(config, 1, 0u8)?.into(),
                    role: tensor.scalar(config, 2, 0u8)?.into(),
                    physical_shape: tensor.vector(config, 3)?,
                    logical_shape: tensor.vector(config, 4)?,
                    scales: tensor.vector(config, 6)?,
                    zero_points: tensor.vector(config, 7)?,
                    byte_size: tensor.scalar(config, 8, 0u32)?,
                    data_offset: tensor.scalar(config, 9, 0u32)?,
                    flags: tensor.scalar(config, 12, 1u32)?,
                });
            }
            let mut operators = Vec::new();
            for operator in subgraph.tables(config, 1)? {
                operators.push(OperatorMetadata {
                    operator_type: operator.string(config, 1)?,
                    name: operator.string(config, 2)?,
                    execution_kind: operator.scalar(config, 3, 0u8)?,
                    input_indices: operator.vector(config, 4)?,
                    output_indices: operator.vector(config, 5)?,
                    task_counts: operator.vector(config, 9)?,
                    task_flags: operator.vector(config, 10)?,
                });
            }
            subgraphs.push(SubgraphMetadata {
                tensors,
                operators,
                input_indices: subgraph.vector(config, 2)?,
                output_indices: subgraph.vector(config, 3)?,
            });
        }
        Ok(Self {
            schema_version: root.scalar(config, 0, 0u32)?,
            target: root.string(config, 1)?,
            compiler: root.string(config, 5)?,
            platform: root.string(config, 6)?,
            source_format: root.string(config, 7)?,
            subgraphs,
        })
    }
}

/// A FlatBuffer table: its position in the buffer and its vtable.
#[derive(Clone, Copy, Debug)]
struct FlatTable {
    position: usize,
    vtable: usize,
    vtable_size: usize,
    object_size: usize,
}

impl FlatTable {
    fn new(buf: &[u8], position: usize) -> Result<Self, Error> {
        let vtable = (position as i64)
            .checked_sub(read::<i32>(buf, position)? as i64)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or(Error::Malformed("vtable offset"))?;
        let vtable_size = read::<u16>(buf, vtable)? as usize;
        let object_size = read::<u16>(buf, vtable + 2)? as usize;
        if vtable_size < 4 || !vtable_size.is_multiple_of(2) {
            return Err(Error::Malformed("vtable size"));
        }
        if vtable + vtable_size > buf.len() || position + object_size > buf.len() {
            return Err(Error::Malformed("table outside buffer"));
        }
        Ok(Self {
            position,
            vtable,
            vtable_size,
            object_size,
        })
    }

    /// Position of field `slot` (which is `width` bytes wide), if present.
    fn field(&self, buf: &[u8], slot: usize, width: usize) -> Result<Option<usize>, Error> {
        let entry = 4 + slot * 2;
        if entry + 2 > self.vtable_size {
            return Ok(None);
        }
        let offset = read::<u16>(buf, self.vtable + entry)? as usize;
        if offset == 0 {
            return Ok(None);
        }
        if offset + width > self.object_size {
            return Err(Error::Malformed("field outside table"));
        }
        Ok(Some(self.position + offset))
    }

    fn scalar<T: Pod>(&self, buf: &[u8], slot: usize, default: T) -> Result<T, Error> {
        match self.field(buf, slot, size_of::<T>())? {
            Some(position) => read(buf, position),
            None => Ok(default),
        }
    }

    /// Target of the offset field `slot` (strings, vectors, sub-tables).
    fn reference(&self, buf: &[u8], slot: usize) -> Result<Option<usize>, Error> {
        let Some(position) = self.field(buf, slot, 4)? else {
            return Ok(None);
        };
        let relative = read::<u32>(buf, position)? as usize;
        if relative == 0 {
            return Err(Error::Malformed("null offset"));
        }
        Ok(Some(position + relative))
    }

    fn string(&self, buf: &[u8], slot: usize) -> Result<Option<String>, Error> {
        let Some(position) = self.reference(buf, slot)? else {
            return Ok(None);
        };
        let length = read::<u32>(buf, position)? as usize;
        let bytes = buf
            .get(position + 4..position + 4 + length)
            .ok_or(Error::Malformed("string outside buffer"))?;
        String::from_utf8(bytes.to_vec())
            .map(Some)
            .map_err(|_| Error::InvalidUtf8)
    }

    fn vector<T: Pod>(&self, buf: &[u8], slot: usize) -> Result<Vec<T>, Error> {
        let Some(position) = self.reference(buf, slot)? else {
            return Ok(Vec::new());
        };
        let length = read::<u32>(buf, position)? as usize;
        (0..length)
            .map(|index| read(buf, position + 4 + index * size_of::<T>()))
            .collect()
    }

    fn tables(&self, buf: &[u8], slot: usize) -> Result<Vec<FlatTable>, Error> {
        let Some(position) = self.reference(buf, slot)? else {
            return Ok(Vec::new());
        };
        let length = read::<u32>(buf, position)? as usize;
        (0..length)
            .map(|index| {
                let element = position + 4 + index * 4;
                FlatTable::new(buf, element + read::<u32>(buf, element)? as usize)
            })
            .collect()
    }
}

/// The `T` stored at `offset`, bounds-checked. FlatBuffers are little-endian,
/// like every supported host (see the check in lib.rs).
fn read<T: Pod>(buf: &[u8], offset: usize) -> Result<T, Error> {
    let bytes = offset
        .checked_add(size_of::<T>())
        .and_then(|end| buf.get(offset..end))
        .ok_or(Error::Malformed("offset outside buffer"))?;
    Ok(bytemuck::pod_read_unaligned(bytes))
}
