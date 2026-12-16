"""Small trainings on synthetic files in TRIDENT's format (h5, features and coords)."""

import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from aegis.mil_models.models_factory import mil_model_factory

ROOT = Path(__file__).parents[1]
DIM = 8
MODELS = [
    "att_mil",
    "trans_mil",
    "dsmil",
    "max_mil",
    "mean_mil",
    "s4model",
    "wikgmil",
    "diffabmil",
    "hgachc",
    "rrtmil",
    "moemil",
]


@pytest.fixture
def slides(tmp_path):
    """24 slides; those of class 1 have a few tiles that differ."""
    rng, rows = np.random.default_rng(0), []
    for k in range(24):
        features = rng.normal(size=(40, DIM)).astype(np.float32)
        features[:5, 0] += 6 * (k % 2)
        with h5py.File(tmp_path / f"s{k}.h5", "w") as f:
            f["features"] = features
            f["coords"] = rng.integers(0, 50, (40, 2)) * 448
        rows.append({"slide_id": f"s{k}", "case_id": f"s{k}", "label": k % 2})
    for name, part in (("train", rows[:12]), ("val", rows[12:18]), ("test", rows[18:])):
        pd.DataFrame(part).to_csv(tmp_path / f"{name}.csv", index=False)
    return tmp_path


@pytest.mark.parametrize("model_type", ["att_mil", "trans_mil", "dsmil"])
def test_training_finishes(slides, model_type):
    options = f"""--use_hdf5 --data_root_dir {slides} --in_dim {DIM} --backbone none
        --train_csv train.csv --val_csv val.csv --test_csv test.csv
        --task toy --task_type classification --exp_code toy --results_dir results
        --model_type {model_type} --max_epochs 2 --num_workers 1 --k 1 --k_start 0"""
    run = subprocess.run(
        [sys.executable, ROOT / "train_mil_run.py", *options.split()],
        cwd=slides,
        capture_output=True,
        text=True,
        check=False,
    )

    # The exit code is 0 even after an error; only a finished fold writes the summary
    summary = slides / "results/toy_s1/summary.csv"
    assert summary.exists(), run.stdout[-3000:] + run.stderr[-3000:]
    metrics = pd.read_csv(summary).iloc[0]
    # 0 is the fallback for a metric that was not logged
    assert metrics["test_acc"] > 0 and metrics["val_acc"] > 0


@pytest.mark.parametrize("model_type", MODELS)
def test_model_classifies_and_trains_all_its_weights(model_type):
    args = Namespace(
        model_type=model_type, n_classes=3, drop_out=0.1, task_type="classification"
    )
    model = mil_model_factory(args, in_dim=DIM)
    logits, probabilities, *_ = model(torch.randn(1, 40, DIM))
    assert logits.shape == (1, 3)
    assert torch.allclose(probabilities, logits.softmax(1))
    torch.nn.functional.cross_entropy(logits, torch.tensor([1])).backward()
    assert not [name for name, p in model.named_parameters() if p.grad is None]


@pytest.mark.parametrize("model_type", MODELS)
def test_model_uses_metadata(model_type):
    """Features narrower than the bag representation, as with most encoders they differ in width."""
    args = Namespace(
        model_type=model_type,
        n_classes=3,
        drop_out=0.0,
        task_type="classification",
        metadata_dim=5,
    )
    model = mil_model_factory(args, in_dim=DIM).eval()
    bag = torch.randn(1, 40, DIM)
    with torch.no_grad():
        logits = [
            model(bag, metadata=m)[0] for m in (torch.eye(5)[:1], torch.eye(5)[1:2])
        ]
    assert not torch.allclose(*logits)


@pytest.mark.parametrize("model_type", MODELS)
def test_bags_of_a_batch_do_not_influence_each_other(model_type):
    args = Namespace(
        model_type=model_type, n_classes=3, drop_out=0.0, task_type="classification"
    )
    model = mil_model_factory(args, in_dim=DIM).eval()
    bags = torch.randn(2, 40, DIM)
    with torch.no_grad():
        together, alone = (
            model(bags)[0],
            torch.cat([model(bag[None])[0] for bag in bags]),
        )
    # Not exact for trans_mil: its published attention is scaled by the batch's largest value
    assert torch.allclose(together, alone, atol=1e-2)
