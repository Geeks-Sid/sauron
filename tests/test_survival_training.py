"""Survival training on synthetic patients whose features hold their risk."""

import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from aegis.data.data_utils import get_dataloader
from aegis.data.survMILDataset import SurvivalDataManager
from aegis.training.lightning_module import aegis

ROOT = Path(__file__).parents[1]
DIM = 8
COLUMNS = {"time_column": "months", "event_column": "event", "verbose": False}


@pytest.fixture
def patients(tmp_path):
    """80 patients, every second one with two slides; a higher risk means an earlier event."""
    rng, rows = np.random.default_rng(0), []
    for k in range(80):
        risk = rng.random()
        patient = {
            "case_id": f"p{k}",
            "months": 60 * (1 - risk) + rng.random(),
            "event": int(rng.random() < 0.7),
        }
        for s in range(1 + k % 2):
            features = rng.normal(size=(20 + k % 3, DIM)).astype(np.float32)
            features[:, 0] += 6 * risk
            with h5py.File(tmp_path / f"p{k}_{s}.h5", "w") as f:
                f["features"] = features
                f["coords"] = rng.integers(0, 50, (len(features), 2)) * 448
            rows.append({"slide_id": f"p{k}_{s}", **patient})
    slides = pd.DataFrame(rows)
    slides.to_csv(tmp_path / "all.csv", index=False)
    number = slides["case_id"].str[1:].astype(int)
    slides[number < 48].to_csv(tmp_path / "train.csv", index=False)
    slides[(number >= 48) & (number < 64)].to_csv(tmp_path / "val.csv", index=False)
    slides[number >= 64].to_csv(tmp_path / "test.csv", index=False)
    return tmp_path


SPLIT_FILES = "--train_csv train.csv --val_csv val.csv --test_csv test.csv --k 1"


@pytest.mark.parametrize(
    "data, batch_size",
    [(SPLIT_FILES, 1), (SPLIT_FILES, 4), ("--dataset_csv all.csv --k 2", 1)],
)
def test_training_learns_the_risk(patients, data, batch_size):
    # mean_mil, as the risk is in the mean of the tiles: attention settles on a few noisy ones
    options = f"""{data} --k_start 0 --use_hdf5 --data_root_dir {patients} --in_dim {DIM}
        --time_col months --event_col event --backbone none --model_type mean_mil
        --task toy --task_type survival --exp_code toy --results_dir results
        --batch_size {batch_size} --max_epochs {8 * batch_size} --lr 1e-3 --num_workers 1"""
    run = subprocess.run(
        [sys.executable, ROOT / "train_mil_run.py", *options.split()],
        cwd=patients,
        capture_output=True,
        text=True,
        check=False,
    )
    summary = patients / "results/toy_s1/summary.csv"
    assert summary.exists(), run.stdout[-3000:] + run.stderr[-3000:]
    mean = pd.read_csv(summary).set_index("folds").loc["mean"]
    assert mean["test_c_index"] > 0.8 and mean["val_c_index"] > 0.8


def test_split_files_select_their_own_patients(patients):
    files = {f"{s}_csv": patients / f"{s}.csv" for s in ("train", "val", "test")}
    manager = SurvivalDataManager(data_directory=str(patients), **files, **COLUMNS)
    manager.create_splits_from_generating_function(k=1)
    assert manager.set_next_fold_from_generator(0)
    for split, path in files.items():
        chosen = getattr(manager, split.replace("_csv", "_patient_ids"))
        assert set(chosen) == set(pd.read_csv(path)["case_id"])


def test_generated_folds_use_every_patient_once(patients):
    manager = SurvivalDataManager(
        csv_path=patients / "all.csv", data_directory=str(patients), **COLUMNS
    )
    manager.create_splits_from_generating_function(k=2)
    while manager.set_next_fold_from_generator():
        splits = (
            manager.train_patient_ids,
            manager.val_patient_ids,
            manager.test_patient_ids,
        )
        assert sorted(sum(splits, [])) == sorted(manager.all_patient_ids)
        assert all(len(split) >= 8 for split in splits)


def test_loss_is_the_likelihood_of_event_or_censoring(patients):
    manager = SurvivalDataManager(
        csv_path=patients / "all.csv", data_directory=str(patients), **COLUMNS
    )
    manager.create_splits_from_generating_function(k=1)
    manager.set_next_fold_from_generator()
    dataset = manager.get_mil_datasets(mode="path", use_hdf5=True)[0]
    args = Namespace(
        model_type="att_mil",
        backbone="none",
        in_dim=DIM,
        n_classes=manager.num_classes,
        drop_out=0.0,
        task_type="survival",
        bag_loss="nll_surv",
        alpha_surv=0.0,
    )
    module = aegis(args).eval()
    assert manager.num_classes == manager.n_bins == 4

    loader = get_dataloader(
        dataset,
        num_workers=0,
        persistent_workers=False,
        prefetch_factor=None,
        collate_fn_type="survival",
    )
    seen = set()
    for row, batch in zip(dataset.patient_data.itertuples(), loader):
        with torch.no_grad():
            hazards = module.model(batch[0])[0][0]
            loss = module._get_outputs_and_loss(batch)["loss"]
        time_bin = np.searchsorted(manager.survival_bins, row.months, side="right") - 1
        likelihood = torch.prod(
            1 - hazards[:time_bin]
        )  # survived the earlier bins, and
        likelihood *= hazards[time_bin] if row.event else 1 - hazards[time_bin]
        assert torch.isclose(loss, -torch.log(likelihood), atol=1e-5)
        seen.add((int(time_bin), row.event))
    assert len(seen) == 8  # every time bin, with and without an event
