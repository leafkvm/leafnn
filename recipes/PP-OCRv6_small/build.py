# SPDX-FileCopyrightText: 2026 LeafKVM Developers <i@kvm.rs>
# SPDX-License-Identifier: AGPL-3.0-only
"""Builds PP-OCRv6 small for the RV1126B NPU, in the form leafnn-ppocr runs.

usage: python -I build.py --screens DIR [DIR ...] --work WORK [--out OUT] [--jobs N] [TARGET ...]

TARGET is any of the targets below (default: all):
  det_1920x1088  text detector for whole 1920x1080 screens
  det_1440x832   text detector for screen regions up to 1440x832, and for
                 whole screens scaled down to 0.75
  det_640x640    text detector for screen regions up to 640x640
  rec_960        text recognizer, 48 x 960 input

--screens: calibration screens rendered by screens.py, one directory per
seed, in this order: --seed 7, 8, 9, 10, 11. The recognizer calibrates on the
first; the detectors calibrate on ScreenSpot screenshots.

The upstream ONNX models and the ScreenSpot screenshots are downloaded into
WORK at pinned revisions and checked against their SHA-256; edited graphs,
calibration inputs and each target's build log also go there. RKNN
Toolkit's calibration runs on one core, so targets build in parallel,
--jobs at a time (default: all). OUT (default: models/ next to this script)
receives for each target PP-OCRv6_small_<target>.rknn and its manifest
(.json), the recognizer's dictionary (PP-OCRv6_small_dict.txt) and the
license files that must accompany the models.

Requires the packages in requirements.txt (RKNN Toolkit 2 runs on x86-64
Linux with Python 3.12).
"""

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import struct
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
from PIL import Image

HERE = Path(__file__).resolve().parent
NAME = "PP-OCRv6_small"

UPSTREAM = {
    "det": dict(
        repo="PaddlePaddle/PP-OCRv6_small_det_onnx",
        revision="28fe5895c24fd108c19eb3e8479f4ab385fbfc62",
        files={
            "inference.onnx": "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
            "inference.yml": "193f435274bf9f0b5f71a929bbfbcf148282df7e633b34e7c373e8f44741b516",
        },
    ),
    "rec": dict(
        repo="PaddlePaddle/PP-OCRv6_small_rec_onnx",
        revision="b8f84f0b80c529de40b4fbb3544b84fa7233a513",
        files={
            "inference.onnx": "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
            "inference.yml": "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1",
        },
    ),
}

# Real screenshots for calibration: ScreenSpot (Apache-2.0), a GUI grounding
# benchmark. Its landscape desktop and web screenshots at least 1280 pixels
# wide are used; phone screens and downscaled captures are not.
SCREENSPOT = dict(
    repo="bevaya/ScreenSpot",
    revision="0be08781e2e188582f6131625ae1598d443b4d5d",
    files={
        "data/test-00000-of-00003.parquet": "ff06d312270eecc9d9ac968a51ceb0bc54f80cfda691ccccb8ebf4b4e5faa8fb",
        "data/test-00001-of-00003.parquet": "d48b8275f9dcff56f9c1bfedafbeb018cc200cbb649f8a92299cba0a9130891a",
        "data/test-00002-of-00003.parquet": "a28a1e9f027003730c1375550bfdd3b212d0c0b5c24b338140309a2af3674e5b",
    },
)

# Written next to the models as NOTICE, with LICENSE (their license,
# AGPL-3.0) and LICENSE-APACHE (the upstream models' license).
NOTICE = f"""PP-OCRv6_small for the RV1126B NPU
Copyright (c) 2026 LeafKVM Developers <i@kvm.rs>

This recipe and the models it builds are licensed under the GNU Affero
General Public License, version 3 only (LICENSE).

The models are derived from PaddlePaddle's PP-OCRv6_small text detection and
recognition models, which are licensed under the Apache License, Version 2.0
(LICENSE-APACHE):

  https://huggingface.co/{UPSTREAM['det']['repo']}
    revision {UPSTREAM['det']['revision']}
  https://huggingface.co/{UPSTREAM['rec']['repo']}
    revision {UPSTREAM['rec']['revision']}

build.py changes them as follows:
- the input shapes are fixed and constant expressions folded;
- detector: the two stride-2 transposed convolutions ending the head are
  rewritten as 1x1 convolutions at quarter resolution, whose 16 output
  channels are the 4x4 sub-pixels of the probability map;
- detector: two convolutions of concatenated features are split into sums of
  convolutions over the parts;
- recognizer: the final Softmax is removed and the classifier (MatMul and
  bias) is rewritten as a 1x1 convolution;
- weights and activations are quantized to INT8 and the models compiled for
  the RV1126B with RKNN Toolkit 2.

The quantization was calibrated on screenshots from ScreenSpot
(https://huggingface.co/datasets/{SCREENSPOT['repo']}, Apache-2.0) and on
synthetic screens rendered by screens.py; neither is distributed with the
models.

The recognizer's character dictionary (PP-OCRv6_small_dict.txt) is taken
unchanged from the upstream model's inference.yml.
"""


# Paddle decodes images as BGR and normalizes them in that channel order:
# ImageNet statistics for the detector, [-1, 1] for the recognizer.
DET_INPUT = dict(order="bgr", mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
                 std=[0.229 * 255, 0.224 * 255, 0.225 * 255], pad=0)
REC_INPUT = dict(order="bgr", mean=[127.5] * 3, std=[127.5] * 3, pad=128)

# Pad columns between text lines packed side by side into one recognizer
# input. Calibration inputs are packed the way leafnn-ppocr packs them at run
# time (its --pack-gap), so the quantization sees the same kind of input.
PACK_GAP = 8

# Calibration choices are the ones that read the synthetic test screens, and
# regions cut from them, best end to end. The full-size detector calibrates
# min/max ("normal") on 105 ScreenSpot screenshots: more images widen the
# ranges and read worse, and KL divergence did worse at this size while taking
# ten times longer. The smaller detectors calibrate KL divergence on every
# ScreenSpot screenshot once: the 1440x832 one on whole screenshots, the
# 640x640 one on a region of each (`regions`); fewer images, a random subset,
# min/max, or whole 640x640 crops without padding read worse. The recognizer
# calibrates KL divergence on lines of synthetic screens, which have line
# boxes.
TARGETS = {
    "det_1920x1088": dict(kind="det", height=1088, width=1920, algorithm="normal", screen_sets=0, screenspot=105),
    "det_1440x832": dict(kind="det", height=832, width=1440, algorithm="kl_divergence", screen_sets=0, screenspot=262),
    "det_640x640": dict(kind="det", height=640, width=640, algorithm="kl_divergence", screen_sets=0, screenspot=0,
                        regions=262),
    "rec_960": dict(kind="rec", height=48, width=960, algorithm="kl_divergence", screen_sets=1, screenspot=0),
}


def download(spec, folder, kind="models"):
    """The files of a Hugging Face repository at a pinned revision, downloaded
    once into `folder` and checked."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for file, digest in spec["files"].items():
        path = folder / Path(file).name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            prefix = "" if kind == "models" else f"{kind}/"
            url = f"https://huggingface.co/{prefix}{spec['repo']}/resolve/{spec['revision']}/{file}"
            print(f"downloading {url}")
            with urllib.request.urlopen(url) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise SystemExit(f"{url}: SHA-256 mismatch")
            path.write_bytes(data)
        paths[file] = path
    return paths


def upstream(work, kind):
    """The upstream model files."""
    return download(UPSTREAM[kind], work / "upstream" / kind)


def screenspot(work, devices="desktop"):
    """ScreenSpot's screenshots as PNG files (one per screenshot; the dataset
    repeats them once per instruction): with `devices="desktop"` only the
    landscape desktop and web ones at least 1280 pixels wide, with "all"
    every one, phones and tablets included."""
    import io

    import pyarrow.parquet as pq

    folder = work / "screenspot"
    screens = folder / "screens"
    screens.mkdir(parents=True, exist_ok=True)
    seen, paths = set(), []
    for parquet in download(SCREENSPOT, folder, "datasets").values():
        table = pq.read_table(parquet, columns=["file_name", "data_source", "image"])
        rows = zip(table["file_name"].to_pylist(), table["data_source"].to_pylist(), table["image"].to_pylist())
        for name, source, image in rows:
            if name in seen:
                continue
            seen.add(name)
            img = Image.open(io.BytesIO(image["bytes"])).convert("RGB")
            phone = source in ("ios", "android")
            if devices == "desktop" and (phone or img.width < img.height or img.width < 1280):
                continue
            path = screens / f"{Path(name).stem}.png"
            if not path.exists():
                img.save(path)
            paths.append(path)
    return sorted(paths)


# ---------------------------------------------------------------- graph edits


def fix_shape(model, shape):
    """Pins the input shape and folds the shape arithmetic."""
    from onnxsim import simplify

    inp = model.graph.input[0]
    for dim, value in zip(inp.type.tensor_type.shape.dim, shape):
        dim.Clear()
        dim.dim_value = value
    model, ok = simplify(model, overwrite_input_shapes={inp.name: shape})
    assert ok, "onnxsim check failed"
    return model


def const(model, name):
    for init in model.graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)
    for node in model.graph.node:
        if node.op_type == "Constant" and node.output[0] == name:
            return numpy_helper.to_array(node.attribute[0].t)
    raise KeyError(name)


def det_head_unshuffled(model):
    """Rewrites the end of the detector head, two k=2/s=2 ConvTransposes
    (with their bias Adds, the ReLU between them and the final Sigmoid), as
    1x1 convolutions at quarter resolution. A k=2/s=2 transposed convolution
    maps each input pixel to its own 2x2 output block, so this is exactly
    equivalent: output channel 4r + c holds pixel (4y + r, 4x + c), and the
    H x W x 1 map becomes H/4 x W/4 x 16. Sixteen INT8 channels fill the NPU's
    output vector, where one channel would be padded sixteenfold."""
    g = model.graph
    nodes = list(g.node)
    tail_types = ["ConvTranspose", "Add", "Relu", "ConvTranspose", "Add", "Sigmoid"]
    assert [n.op_type for n in nodes[-6:]] == tail_types, [n.op_type for n in nodes[-6:]]
    ct1, add1, _, ct2, add2, _ = nodes[-6:]
    assert len(ct1.input) == 2 and len(ct2.input) == 2, "ConvTranspose biases are separate Adds"
    w1 = const(model, ct1.input[1])  # [in, mid, 2, 2]
    b1 = const(model, add1.input[1]).reshape(-1)  # [mid]
    w2 = const(model, ct2.input[1])  # [mid, 1, 2, 2]
    b2 = const(model, add2.input[1]).reshape(-1)  # [1]
    cin, cmid = w1.shape[0], w1.shape[1]
    # Stage A: channel (dy * 2 + dx) * mid + co.
    wa = np.zeros((4 * cmid, cin, 1, 1), np.float32)
    ba = np.zeros(4 * cmid, np.float32)
    for dy in range(2):
        for dx in range(2):
            for co in range(cmid):
                a = (dy * 2 + dx) * cmid + co
                wa[a, :, 0, 0] = w1[:, co, dy, dx]
                ba[a] = b1[co]
    # Stage B: output channel 4 * (2 dy + ey) + (2 dx + ex).
    wb = np.zeros((16, 4 * cmid, 1, 1), np.float32)
    bb = np.full(16, b2[0], np.float32)
    for dy in range(2):
        for dx in range(2):
            for ey in range(2):
                for ex in range(2):
                    k = 4 * (2 * dy + ey) + (2 * dx + ex)
                    wb[k, (dy * 2 + dx) * cmid:(dy * 2 + dx + 1) * cmid, 0, 0] = w2[:, 0, ey, ex]
    x = ct1.input[0]
    for n in nodes[-6:]:
        g.node.remove(n)
    for name, arr in [("ps4_wa", wa), ("ps4_ba", ba), ("ps4_wb", wb), ("ps4_bb", bb)]:
        g.initializer.append(numpy_helper.from_array(arr, name))
    out = g.output[0].name
    g.node.extend([
        helper.make_node("Conv", [x, "ps4_wa", "ps4_ba"], ["ps4_a"], kernel_shape=[1, 1]),
        helper.make_node("Relu", ["ps4_a"], ["ps4_ar"]),
        helper.make_node("Conv", ["ps4_ar", "ps4_wb", "ps4_bb"], ["ps4_b"], kernel_shape=[1, 1]),
        helper.make_node("Sigmoid", ["ps4_b"], [out]),
    ])
    del g.output[0].type.tensor_type.shape.dim[:]
    return model


def split_concat_conv(model, concat_name):
    """Conv(Concat(x0, x1, ...)) -> Conv0(x0) + Conv1(x1) + ..., the weights
    split along input channels (the bias on the first part). Exactly
    equivalent in real arithmetic; the NPU no longer copies every input into
    a concatenated buffer, which costs memory bandwidth at full resolution."""
    g = model.graph
    shapes = {vi.name: [d.dim_value for d in vi.type.tensor_type.shape.dim]
              for vi in onnx.shape_inference.infer_shapes(model).graph.value_info}
    cat = next(n for n in g.node if n.name == concat_name)
    users = [n for n in g.node if cat.output[0] in n.input]
    assert len(users) == 1 and users[0].op_type == "Conv", [u.op_type for u in users]
    conv = users[0]
    assert helper.get_attribute_value(next(a for a in cat.attribute if a.name == "axis")) == 1
    w = const(model, conv.input[1])
    b = const(model, conv.input[2]) if len(conv.input) > 2 else np.zeros(w.shape[0], np.float32)
    attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
    assert attrs.get("group", 1) == 1
    parts, c0 = [], 0
    for k, x in enumerate(cat.input):
        c = shapes[x][1]
        wk = numpy_helper.from_array(np.ascontiguousarray(w[:, c0:c0 + c]), f"{conv.name}_w{k}")
        bk = numpy_helper.from_array((b if k == 0 else np.zeros_like(b)).astype(np.float32), f"{conv.name}_b{k}")
        g.initializer.extend([wk, bk])
        parts.append(helper.make_node("Conv", [x, wk.name, bk.name], [f"{conv.name}_part{k}"], **attrs))
        c0 += c
    assert c0 == w.shape[1]
    idx = list(g.node).index(conv)
    nodes = parts[:]
    acc = parts[0].output[0]
    for k in range(1, len(parts)):
        out = conv.output[0] if k == len(parts) - 1 else f"{conv.name}_sum{k}"
        nodes.append(helper.make_node("Add", [acc, parts[k].output[0]], [out]))
        acc = out
    g.node.remove(conv)
    g.node.remove(cat)
    for j, n in enumerate(nodes):
        g.node.insert(idx - 1 + j, n)
    onnx.checker.check_model(model)
    return model


def rec_head_conv(model):
    """Replaces the recognizer's Squeeze -> Transpose -> MatMul -> Add [->
    Softmax] by one 1x1 Conv whose output stays [1, classes, 1, T]: no
    transpose on the NPU, and the classes become channels, which the CPU's
    argmax reads block by block. Softmax is dropped: greedy CTC decoding only
    needs the argmax, which it does not change."""
    g = model.graph
    nodes = list(g.node)
    if nodes[-1].op_type == "Softmax":
        g.node.remove(nodes[-1])
        nodes = nodes[:-1]
    sq, tp, mm, add = nodes[-4:]
    assert [n.op_type for n in (sq, tp, mm, add)] == ["Squeeze", "Transpose", "MatMul", "Add"]
    w = const(model, mm.input[1])  # [hidden, classes]
    b = const(model, add.input[1]).reshape(-1)
    x = sq.input[0]
    for n in (sq, tp, mm, add):
        g.node.remove(n)
    g.initializer.append(numpy_helper.from_array(
        np.ascontiguousarray(w.T[:, :, None, None]).astype(np.float32), "head_w"))
    g.initializer.append(numpy_helper.from_array(b.astype(np.float32), "head_b"))
    out = g.output[0]
    out.name = "logits_nchw"
    del out.type.tensor_type.shape.dim[:]
    g.node.append(helper.make_node("Conv", [x, "head_w", "head_b"], ["logits_nchw"], kernel_shape=[1, 1]))
    return model


def prune(model):
    """Drops initializers that no node reads any more."""
    used = {i for n in model.graph.node for i in n.input}
    keep = [t for t in model.graph.initializer if t.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep)
    return model


# ---------------------------------------------------------------- calibration


def sample(real, count):
    """`count` of the ScreenSpot screenshots, the same ones on every build (all
    of them, in order, when `count` is their number)."""
    rng = np.random.default_rng(0)
    return [real[i] for i in sorted(rng.choice(len(real), count, replace=False))]


def frame(png):
    """A screenshot scaled down (area filter) to fit 1440x810, as RGB. Most of
    ScreenSpot's are 2x captures (2560x1440 web pages, Retina macOS windows):
    this brings their text near the size it has on a 1920x1080 screen, as
    whole screenshots scaled to the 1440x832 detector have it too; regions
    cut from them read best at this scale (better than at 1920x1080 or
    1280x720)."""
    import cv2

    img = np.asarray(Image.open(png).convert("RGB"))
    scale = min(1440 / img.shape[1], 810 / img.shape[0])
    if scale < 1:
        img = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return img


def region_calibration(folder, pngs, height, width):
    """Screen regions as a user might pick them to read, as leafnn-ppocr feeds
    them to the detector: from each screenshot (as `frame` gives it), a
    rectangle of random size and place, at most height x width, at its own
    scale, padded with black at the bottom and right, as BGR."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    files = []
    for png in pngs:
        img = frame(png)
        h = int(rng.integers(32, min(height, img.shape[0]) + 1))
        w = int(rng.integers(64, min(width, img.shape[1]) + 1))
        y, x = int(rng.integers(img.shape[0] - h + 1)), int(rng.integers(img.shape[1] - w + 1))
        canvas = np.zeros((height, width, 3), np.uint8)
        canvas[:h, :w] = img[y:y + h, x:x + w, ::-1]
        path = folder / f"region_{len(files)}.png"
        Image.fromarray(canvas).save(path)
        files.append(path)
    return files


def det_calibration(folder, pngs, height, width):
    """Whole screens as leafnn-ppocr feeds them to the detector: scaled down
    (area filter) to fit height x width if larger, padded with black at the
    bottom and right, as BGR."""
    import cv2

    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for png in pngs:
        img = np.asarray(Image.open(png).convert("RGB"))
        scale = min(width / img.shape[1], height / img.shape[0])
        if scale < 1:
            size = (min(width, round(img.shape[1] * scale)), min(height, round(img.shape[0] * scale)))
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        canvas = np.zeros((height, width, 3), np.uint8)
        h, w = min(height, img.shape[0]), min(width, img.shape[1])
        canvas[:h, :w] = img[:h, :w, ::-1]
        path = folder / f"{png.parent.name}_{png.name}"
        Image.fromarray(canvas).save(path)
        files.append(path)
    return files


def rec_calibration(folder, screens, width, limit=120):
    """Recognizer inputs packed like leafnn-ppocr packs them: the screens'
    text lines (ground-truth boxes grown a little, as detector boxes are),
    resized to height 48, split at `width`, then placed left to right in a
    random order, PACK_GAP columns apart on 8-column steps, padded with 128."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    pieces = []
    for png in [p for d in screens for p in sorted(d.glob("*.png"))]:
        img = np.asarray(Image.open(png).convert("RGB"))
        for line in json.loads(png.with_suffix("").with_suffix(".gt.json").read_text())["lines"]:
            x0, y0, x1, y1 = [int(round(v)) for v in line["box"]]
            pad = max(2, (y1 - y0) // 4)
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(img.shape[1], x1 + pad), min(img.shape[0], y1 + pad)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            crop = img[y0:y1, x0:x1, ::-1]
            nw = max(1, math.ceil(48 * crop.shape[1] / crop.shape[0]))
            line48 = np.asarray(Image.fromarray(np.ascontiguousarray(crop)).resize((nw, 48), Image.BILINEAR))
            for s0 in range(0, nw, width):
                pieces.append(line48[:, s0:s0 + width])
    inputs, canvas, x = [], None, 0
    for k in rng.permutation(len(pieces)):
        piece = pieces[k]
        if canvas is None or x + piece.shape[1] > width:
            if canvas is not None:
                inputs.append(canvas)
            if len(inputs) >= limit:
                break
            canvas, x = np.full((48, width, 3), 128, np.uint8), 0
        canvas[:, x:x + piece.shape[1]] = piece
        x = (x + piece.shape[1] + PACK_GAP + 7) // 8 * 8
    files = []
    for i, image in enumerate(inputs):
        path = folder / f"{i}.png"
        Image.fromarray(image).save(path)
        files.append(path)
    return files


# ---------------------------------------------------------------- filling

# RKNN Toolkit leaves some bytes of a .rknn file uninitialized: the file
# header's reserved fields, and the padding of each weight tensor's
# allocation past its shape (e.g. 512 bytes allocated for 16 used). Nothing
# reads them; they are overwritten with this pattern so that the files carry
# no leftover memory of the machine that built them.
FILL = b"LEAFKVM-AGPLV3"
ELEMENT_BYTES = {0: 2, 1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 10: 2, 12: 4}  # by data type
PLAIN_FORMATS = {0, 1, 2, 64}  # undefined, NHWC, NCHW, NC1HWC2
WEIGHT_ROLES = {4, 8}


def fill_uninitialized(path):
    """Overwrites the bytes RKNN Toolkit leaves uninitialized in the .rknn file
    at `path` with FILL, and returns how many. Weight tensors whose used size
    is unclear (packed formats, 4-bit or unknown types) are left as they are.
    The model metadata is a FlatBuffer after the weight section."""
    data = bytearray(path.read_bytes())
    _, task, _, regcmd, _, weight_size, misc = struct.unpack_from("<7I", data, 64)
    weights = 128 + task + regcmd + misc

    def u32(pos):
        return struct.unpack_from("<I", data, pos)[0]

    def table(ref):
        """The field positions, by slot, of the table `ref` points to."""
        pos = ref + u32(ref)
        vtable = pos - struct.unpack_from("<i", data, pos)[0]
        count = (struct.unpack_from("<H", data, vtable)[0] - 4) // 2
        return {slot: pos + offset for slot, offset in enumerate(struct.unpack_from(f"<{count}H", data, vtable + 4))
                if offset}

    def vector(fields, slot):
        """The element positions of the vector a table's field points to."""
        if slot not in fields:
            return []
        start = fields[slot] + u32(fields[slot])
        return [start + 4 + 4 * i for i in range(u32(start))]

    def scalar(fields, slot, fmt):
        return struct.unpack_from(fmt, data, fields[slot])[0] if slot in fields else 0

    def fill(start, end):
        for i in range(start, end):
            data[i] = FILL[i % len(FILL)]
        return end - start

    filled = fill(24, 56)
    for graph in vector(table(weights + weight_size), 2):
        for ref in vector(table(graph), 0):
            tensor = table(ref)
            if scalar(tensor, 2, "<B") not in WEIGHT_ROLES:
                continue
            element = ELEMENT_BYTES.get(scalar(tensor, 0, "<B"))
            shape = [u32(p) for p in vector(tensor, 3)]
            size, offset = scalar(tensor, 8, "<I"), scalar(tensor, 9, "<I")
            if element is None or scalar(tensor, 1, "<B") not in PLAIN_FORMATS or not shape:
                continue
            if offset + size > weight_size:
                raise ValueError(f"{path}: a weight tensor lies outside the weight section")
            used = element * math.prod(shape)
            if used < size:
                filled += fill(weights + offset + used, weights + offset + size)
    path.write_bytes(data)
    return filled


# ---------------------------------------------------------------- build


def build(target, spec, screens, real, work, out):
    """Builds one target in this process, its output going to
    WORK/build_<target>.log. `real` holds the ScreenSpot screenshots."""
    log = open(work / f"build_{target}.log", "w")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)

    from rknn.api import RKNN

    kind = spec["kind"]
    files = upstream(work, kind)
    shape = [1, 3, spec["height"], spec["width"]]
    model = fix_shape(onnx.load(files["inference.onnx"]), shape)
    used = screens[:spec["screen_sets"]]
    calibration = work / f"calibration_{target}"
    if kind == "det":
        model = det_head_unshuffled(model)
        model = split_concat_conv(split_concat_conv(model, "Concat.0"), "Concat.2")
        pngs = [p for d in used for p in sorted(d.glob("*.png"))]
        if spec["screenspot"]:
            pngs += sample(real, spec["screenspot"])
        images = det_calibration(calibration, pngs, spec["height"], spec["width"])
        if spec.get("regions"):
            images += region_calibration(calibration, sample(real, spec["regions"]), spec["height"], spec["width"])
        manifest = dict(kind="text_detector", input=DET_INPUT)
    else:
        model = rec_head_conv(model)
        images = rec_calibration(calibration, used, spec["width"])
        manifest = dict(kind="text_recognizer", input=REC_INPUT, pack_gap=PACK_GAP)
    dataset = calibration / "dataset.txt"
    dataset.write_text("".join(f"{p}\n" for p in images))
    edited = work / f"{NAME}_{target}.onnx"
    onnx.save(prune(model), edited)

    inp = manifest["input"]
    config = dict(target_platform="rv1126b", mini_rknn=True, optimization_level=3,
                  mean_values=[inp["mean"]], std_values=[inp["std"]], quantized_dtype="w8a8",
                  quantized_algorithm=spec["algorithm"], quantized_method="channel")
    rknn = RKNN(verbose=False)
    assert rknn.config(**config) == 0
    assert rknn.load_onnx(model=str(edited), inputs=[model.graph.input[0].name], input_size_list=[shape]) == 0
    assert rknn.build(do_quantization=True, dataset=str(dataset)) == 0
    rknn_path = out / f"{NAME}_{target}.rknn"
    assert rknn.export_rknn(str(rknn_path)) == 0
    rknn.release()
    print(f"filled {fill_uninitialized(rknn_path)} uninitialized bytes")

    from importlib.metadata import version

    manifest.update(
        model=f"{NAME}_{target}",
        input_shape=shape,
        source=dict(repo=UPSTREAM[kind]["repo"], revision=UPSTREAM[kind]["revision"]),
        calibration=dict(images=len(images), screen_sets=spec["screen_sets"], screenspot=spec["screenspot"],
                         regions=spec.get("regions", 0)),
        toolkit=dict(name="rknn-toolkit2", version=version("rknn-toolkit2"), config=config),
        sha256=hashlib.sha256(rknn_path.read_bytes()).hexdigest(),
    )
    rknn_path.with_suffix(".json").write_text(json.dumps(manifest, indent=1) + "\n")
    sys.stdout.flush()
    return rknn_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--screens", type=Path, nargs="+", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "models")
    parser.add_argument("--jobs", type=int, default=0, help="targets built at once (default: all)")
    parser.add_argument("targets", nargs="*", metavar="TARGET")
    args = parser.parse_args()
    targets = args.targets or list(TARGETS)
    unknown = [t for t in targets if t not in TARGETS]
    if unknown:
        parser.error(f"unknown targets {unknown}; choose from {list(TARGETS)}")
    work, out = args.work.resolve(), args.out.resolve()
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    screens = [d.resolve() for d in args.screens]
    short = [t for t in targets if len(screens) < TARGETS[t]["screen_sets"]]
    if short:
        parser.error(f"{short} need more --screens directories than the {len(screens)} given")

    # Downloads happen here, once, before the targets build side by side.
    for kind in sorted({TARGETS[t]["kind"] for t in targets} | {"rec"}):
        upstream(work, kind)
    devices = {TARGETS[t].get("devices", "desktop") for t in targets
               if TARGETS[t]["screenspot"] or TARGETS[t].get("regions")}
    real = {d: screenspot(work, d) for d in devices}

    failed = []
    # Spawned, not forked: RKNN Toolkit and its libraries start threads.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.jobs or len(targets), mp_context=context) as pool:
        jobs = {pool.submit(build, t, TARGETS[t], screens, real.get(TARGETS[t].get("devices", "desktop"), []),
                            work, out): t for t in targets}
        for job in as_completed(jobs):
            target = jobs[job]
            try:
                path = job.result()
                print(f"built {path.name}: {path.stat().st_size} bytes")
            except Exception as error:
                print(f"{target} failed ({error!r}); see {work / f'build_{target}.log'}")
                failed.append(target)
    if failed:
        raise SystemExit(f"failed: {failed}")

    # The recognizer's character list, unchanged from upstream: one entry per
    # line, without the CTC blank and the trailing space class.
    import yaml

    rec_yml = yaml.safe_load(upstream(work, "rec")["inference.yml"].read_text())
    chars = rec_yml["PostProcess"]["character_dict"]
    (out / f"{NAME}_dict.txt").write_text("".join(f"{c}\n" for c in chars), encoding="utf-8")

    # The models are AGPL-3.0-only (LICENSE) and derived from Apache-2.0
    # upstream models (NOTICE, LICENSE-APACHE): both licenses go with them.
    shutil.copy(HERE / "LICENSE", out / "LICENSE")
    (out / "NOTICE").write_text(NOTICE)
    shutil.copy(HERE.parent.parent / "LICENSE-APACHE", out / "LICENSE-APACHE")


if __name__ == "__main__":
    main()
