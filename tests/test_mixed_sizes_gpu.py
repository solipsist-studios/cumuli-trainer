# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright 2026 Solipsist Studios Inc. (https://solipsist.studio)
"""Cameras of different image sizes train together."""

import json
import os

import pytest
from PIL import Image

from cumuli_trainer.config import build_config

from test_train_gpu import make_dataset


def _enlarge_camera(root, label, factor=2):
    """Give one training camera images (and intrinsics) ``factor`` times the others'."""
    path = os.path.join(root, "transforms_train.json")
    data = json.load(open(path))
    for row in data["frames"]:
        if row["camera_label"] != label:
            continue
        file = os.path.join(root, row["file_path"] + ".png")
        im = Image.open(file)
        im.resize((im.width * factor, im.height * factor), Image.NEAREST).save(file)
        for key in ("w", "h", "fl_x", "fl_y", "cx", "cy"):
            row[key] = row[key] * factor
    json.dump(data, open(path, "w"))


@pytest.mark.gpu
def test_cameras_of_two_sizes_train_in_batches_of_one_size(tmp_path):
    from cumuli_trainer.trainer import Trainer

    ds, out = str(tmp_path / "ds"), str(tmp_path / "out")
    make_dataset(ds)
    _enlarge_camera(ds, "0")
    cfg = build_config({"source_path": ds, "model_path": out, "iterations": 40, "sh_degree": 0, "cameras_per_step": 2,
                        "strategy": {"name": "mcmc", "cap_max": 500, "refine_start": 10, "refine_every": 10, "refine_stop": 30},
                        "test_iterations": [40], "save_iterations": [40], "checkpoint_iterations": [], "log_every": 10})
    trainer = Trainer(cfg, log=lambda m: None)
    data = trainer.data
    assert data.mixed and data.width is None
    seen = []
    for _ in range(8):
        batch = data.next()
        views = batch.index.tolist()
        assert {data.sizes[i] for i in views} == {(batch.width, batch.height)}
        assert tuple(batch.images.shape) == (len(views), batch.height, batch.width, 4)
        for image, i in zip(batch.images, views):   # each row is its own view's image
            assert (image.cpu() == data.images[data.sizes[i]][data.slot[i]].cpu()).all()
        if len(views) == 1:   # the lone large camera pulls as hard as one view of a pair
            assert batch.weights.tolist() == [0.5]
        seen.append(len(views))
    assert 1 in seen and 2 in seen
    summary = trainer.run()
    assert summary["tests"][-1]["psnr_db"] > 10
