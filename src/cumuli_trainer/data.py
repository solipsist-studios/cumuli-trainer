# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright 2026 Solipsist Studios Inc. (https://solipsist.studio)
"""Training images, camera tensors and the time-batched sampler.

Decoded RGBA frames are kept as uint8 (a quarter of float32), on the GPU when
they fit, so a step gathers its batch with one indexing op and no host
transfer. Cameras of a synced rig share timestamps: each step takes one
instant and ``cameras_per_step`` cameras from it, so the Gaussians are sliced
once and rasterised into all of those cameras in one call.

Cameras may have different image sizes. One rasterisation has one size, so the
images are stored per size and every batch is drawn from cameras of one size.
A batch that has fewer cameras than the others only because its size has too
few of them has its colour weights scaled by its share, so each of its views
pulls as hard as a view in a full batch.

The sampler walks epochs. In each epoch every instant's cameras are shuffled
and chunked into batches of ``cameras_per_step``, and the batches of all
instants are shuffled together, so every training view is used once per
epoch. Index tensors for the whole epoch are built up front and moved to the
device in one copy.

Each frame's foreground box (alpha > 0, plus a margin) is measured once at
load time. A batch carries one crop window per view, all the same size, so
losses that are expensive per pixel (SSIM) can run on the crop without a
host synchronisation during training.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch

from .core import cameras as core_cameras
from .core import render as core_render
from .shutter import is_rolling, readout_of

# data_device "auto" keeps the decoded images on the GPU when this much
# memory stays free beside them. Heidi (610 views at 2656x2324, 14.03 GiB
# of images) peaked at 16.2 GiB with a 300k cap and 16.7 GiB with 1M, so
# training needs ~3 GiB on top. Host-resident images cost 4x the time
# there (20.5 vs 4.8 min) because every step waits on the copy. A 260k-splat
# fine-tune at 2048x1792 peaked at 2.7 GiB, so 4 GiB covers the 1M cap too.
GPU_HEADROOM_BYTES = 4 * 2**30
# Host-resident images are pinned and the process holds ~1.7x their size, so
# "auto" refuses to start when that would leave the machine less than this.
# Without the check a 23.6 GiB set filled 60 GB of RAM and froze the box.
HOST_HEADROOM_BYTES = 6 * 2**30
HOST_OVERHEAD = 1.7


def _host_available_bytes():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _load_uint8(dataset, cam) -> np.ndarray:
    if hasattr(dataset, "load_image_uint8"):
        return dataset.load_image_uint8(cam)
    if hasattr(dataset, "image_file"):
        # decode straight to uint8: no float32 copy of every frame
        from PIL import Image
        with Image.open(dataset.image_file(cam)) as im:
            return np.array(im.convert("RGBA"), dtype=np.uint8)
    img = dataset.load_image(cam)
    if img.shape[-1] == 3:
        img = np.concatenate([img, np.ones_like(img[..., :1])], axis=-1)
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def foreground_box(alpha: np.ndarray, margin: int) -> Tuple[int, int, int, int]:
    """``(y0, y1, x0, x1)`` around ``alpha > 0`` grown by ``margin``; the whole
    frame when alpha is empty or full."""
    h, w = alpha.shape
    rows = np.nonzero(alpha.any(axis=1))[0]
    cols = np.nonzero(alpha.any(axis=0))[0]
    if len(rows) == 0:
        return 0, h, 0, w
    return (max(0, rows[0] - margin), min(h, rows[-1] + 1 + margin),
            max(0, cols[0] - margin), min(w, cols[-1] + 1 + margin))


def capture_time(cam) -> float:
    """When the camera took this view's picture, in seconds: the nominal time plus
    its sub-frame offset (cumuli_core Camera.capture_time; older cumuli_core has
    no offsets, so the nominal time)."""
    return float(getattr(cam, "capture_time", cam.time))


@dataclass
class Batch:
    time: float  # seconds, the instant's nominal time (shared by every view)
    index: torch.Tensor  # [C] camera indices on the device
    images: torch.Tensor  # [C, H, W, 4] uint8 on the device
    crop_size: Tuple[int, int]  # (h, w) shared by every view
    crop_origins: List[Tuple[int, int]]  # per view (y0, x0)
    weights: Optional[torch.Tensor] = None  # [C] loss_weight per view, None when all are 1
    width: Optional[int] = None  # of every view in the batch
    height: Optional[int] = None
    times: List[float] = None  # per view, seconds: when that camera took its picture
    views: List[int] = None  # per view, the camera index on the host (same as index)

    def __post_init__(self):
        if self.times is None:
            self.times = [self.time] * int(self.index.shape[0])


class TrainData:
    def __init__(self, dataset, cams: list, device: torch.device, cameras_per_step: int,
                 data_device: str = "auto", seed: int = 0, crop_margin: int = 32, log=print):
        self.cams = cams
        self.device = device
        self.cameras_per_step = int(cameras_per_step)
        self.rng = random.Random(seed)
        self.sizes = [(int(c.width), int(c.height)) for c in cams]
        counts = {size: self.sizes.count(size) for size in sorted(set(self.sizes))}
        self.mixed = len(counts) > 1
        # one size for all, or None: ask the batch or the camera
        self.width, self.height = (None, None) if self.mixed else self.sizes[0]
        if not all(hasattr(c, "loss_weight") for c in cams):
            # An older cumuli-core drops the field at load time, which would
            # train every view at full weight with no sign anything was ignored.
            raise RuntimeError("the installed cumuli-core has no Camera.loss_weight; "
                               "install cumuli-core 0.2.0 or newer")
        n = len(cams)
        nbytes = sum(w * h * 4 for w, h in self.sizes)
        where = data_device
        if where == "auto":
            where = "cpu"
            if device.type == "cuda":
                free, _ = torch.cuda.mem_get_info(device)
                if free - nbytes >= GPU_HEADROOM_BYTES:
                    where = "cuda"
            if where == "cpu":
                avail = _host_available_bytes()
                if avail is not None and nbytes * HOST_OVERHEAD > avail - HOST_HEADROOM_BYTES:
                    raise MemoryError(
                        f"{n} training views need {nbytes / 2**30:.1f} GiB of images and neither the GPU nor the "
                        f"{avail / 2**30:.1f} GiB of free RAM can hold them safely; use fewer cameras or frames, "
                        "or a smaller image size")
        shape = ", ".join(f"{c} views at {w}x{h}"
                          for (w, h), c in counts.items())
        log(f"Loading Training Cameras: {shape}, {nbytes / 2**30:.2f} GiB as uint8 on {where}")
        stores = {(w, h): torch.empty((c, h, w, 4), dtype=torch.uint8,
                                      device=device if where == "cuda" else "cpu",
                                      pin_memory=(where == "cpu" and device.type == "cuda"))
                  for (w, h), c in counts.items()}
        self.boxes = np.zeros((n, 4), dtype=np.int64)
        self.slot: List[int] = []  # a view's row in its size's store
        filled = {size: 0 for size in counts}
        for i, cam in enumerate(cams):
            img = _load_uint8(dataset, cam)
            w, h = size = self.sizes[i]
            if img.shape[:2] != (h, w):
                raise ValueError(f"{cam.image_path}: image is {img.shape[1]}x{img.shape[0]}, "
                                 f"transforms say {w}x{h}")
            self.boxes[i] = foreground_box(img[..., 3] > 0, crop_margin)
            stores[size][filled[size]].copy_(torch.from_numpy(img))
            self.slot.append(filled[size])
            filled[size] += 1
        self.images = stores
        self.on_device = where == "cuda"
        self.viewmats, self.Ks = core_render.camera_tensors(cams, device)
        weights = np.array([c.loss_weight for c in cams], dtype=np.float32)
        self.weighted = bool((weights != 1.0).any())
        self.view_weights = torch.from_numpy(weights).to(device)
        if self.weighted:
            log(f"per-view loss weights: {int((weights != 1.0).sum())} of {n} views differ from 1 "
                f"(min {weights.min():g}, mean {weights.mean():.3g}, max {weights.max():g})")
        # views whose rows were read at different times (readout_s > 0)
        self.rolling = [is_rolling(c) for c in cams]
        if any(self.rolling):
            log(f"rolling shutter: {sum(self.rolling)} of {n} views render each Gaussian at the time "
                f"its raw sensor row was read (readout up to "
                f"{1e3 * max(abs(readout_of(c)) for c in cams):.2f} ms)")
        groups = core_cameras.group_by_time(cams)
        index = {id(c): i for i, c in enumerate(cams)}
        self.times: List[float] = []
        self.groups: List[List[int]] = []
        for t, members in groups.items():
            self.times.append(float(members[0].time))
            self.groups.append([index[id(c)] for c in members])
        self._epoch: list = []
        self._pos = 0
        area = ((self.boxes[:, 1] - self.boxes[:, 0]) * (self.boxes[:, 3] - self.boxes[:, 2])
                / np.array([w * h for w, h in self.sizes])).mean()
        log(f"foreground boxes cover {100 * area:.1f}% of a frame on average")

    def _crop(self, members: List[int]):
        b = self.boxes[members]
        width, height = self.sizes[members[0]]
        hc = int(min(height, -(-int((b[:, 1] - b[:, 0]).max()) // 16) * 16))
        wc = int(min(width, -(-int((b[:, 3] - b[:, 2]).max()) // 16) * 16))
        origins = []
        for y0, y1, x0, x1 in b:
            cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
            oy = int(min(max(cy - hc // 2, 0), height - hc))
            ox = int(min(max(cx - wc // 2, 0), width - wc))
            origins.append((oy, ox))
        return (hc, wc), origins

    def _by_size(self, members: List[int]) -> List[List[int]]:
        """``members`` split into groups of one image size each, in order."""
        groups: dict = {}
        for i in members:
            groups.setdefault(self.sizes[i], []).append(i)
        return list(groups.values())

    def _new_epoch(self) -> None:
        cps = self.cameras_per_step
        batches = []
        for t, instant in zip(self.times, self.groups):
            for members in self._by_size(instant):
                # An instant with visit_weight w is dealt w times per epoch (the fraction by chance), so fast frames
                # (frame_motion.py) get more of the training. Weight 1 draws nothing extra: unweighted runs are unchanged.
                w = max(float(getattr(self.cams[i], "visit_weight", 1.0)) for i in members)
                repeats = int(w)
                if w - repeats > 0 and self.rng.random() < w - repeats:
                    repeats += 1
                for _ in range(max(repeats, 1)):
                    m = list(members)
                    self.rng.shuffle(m)
                    for k in range(0, len(m), cps):
                        chunk = m[k:k + cps]
                        if len(chunk) < cps and len(m) >= cps:
                            # top up a short tail from the same instant so every
                            # batch has the same camera count (same cost per step)
                            pool = [x for x in m if x not in chunk]
                            chunk = chunk + self.rng.sample(pool, cps - len(chunk))
                        batches.append((t, chunk))
        self.rng.shuffle(batches)
        width = max(len(c) for _, c in batches)
        idx = torch.tensor([c + [c[-1]] * (width - len(c)) for _, c in batches], dtype=torch.long)
        idx_dev = idx.to(self.device, non_blocking=True)
        slots = torch.tensor([[self.slot[i] for i in c] + [self.slot[c[-1]]] * (width - len(c)) for _, c in batches],
                             dtype=torch.long)
        idx_img = slots.to(self.device, non_blocking=True) if self.on_device else slots
        self._epoch = []
        for b, (t, chunk) in enumerate(batches):
            size, origins = self._crop(chunk)
            times = [capture_time(self.cams[i]) for i in chunk]
            self._epoch.append((t, idx_dev[b, :len(chunk)], idx_img[b, :len(chunk)], size, origins, times,
                                list(chunk), self.sizes[chunk[0]],
                                len(chunk) / cps if self.mixed and len(chunk) < cps else 1.0))
        self._pos = 0

    def next(self) -> Batch:
        if self._pos >= len(self._epoch):
            self._new_epoch()
        t, idx, idx_img, size, origins, times, views, size_wh, share = self._epoch[self._pos]
        self._pos += 1
        imgs = self.images[size_wh][idx_img]
        if not self.on_device:
            imgs = imgs.to(self.device, non_blocking=True)
        weights = self.view_weights[idx] if self.weighted else None
        if share != 1.0:
            weights = self.view_weights[idx] * share
        return Batch(width=size_wh[0], height=size_wh[1], time=t, index=idx, images=imgs, crop_size=size,
                     crop_origins=origins,
                     weights=weights, times=times, views=views)

    def state_dict(self) -> dict:
        return {"rng": self.rng.getstate()}

    def load_state_dict(self, state: Optional[dict]) -> None:
        if state and "rng" in state:
            self.rng.setstate(state["rng"])
