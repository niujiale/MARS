"""
End-to-end alignment regression tests for the MARS prediction pipeline.

These tests exist because several refactors between MARS 2.x and 3.x moved
position metadata (chromosome, 1-based coordinate, strand, read depth) from
a sidecar `combined.txt` file into the NPZ feature archives and then into
the final `modification_pred.txt`. A small ordering bug anywhere along that
path would silently pair position A's coordinates with position B's
modification-rate prediction — the kind of error you'd only notice when a
downstream analyst asks why their m6A site keeps landing on a U.

What we verify (for every row of `modification_pred.txt`):

  1. `(trans, pos)` resolves to exactly one feature row across all NPZ
     batch files produced by feature extraction.
  2. `strand` and `depth` in the prediction file agree with the NPZ
     metadata at that position.
  3. Running the XGBoost model on that feature row in isolation reproduces
     the `y_pred` value printed in `modification_pred.txt` bit-for-bit.

We run this under both the default single-batch layout AND a forced
multi-batch layout (`--batch 5` yields 8 X_*.npz files for the example
data) so that any shuffle introduced by vstack/concatenation ordering
across NPZ files gets caught.

Run:   pytest tests/                 (from repo root, inside the MARS env)
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from scipy.sparse import csr_matrix


REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_OUT = REPO_ROOT / "data" / "example" / "output"
PRED_FILE = EXAMPLE_OUT / "modification_pred" / "modification_pred.txt"
NPZ_GLOB = str(EXAMPLE_OUT / "feature" / "**" / "forward" / "Xdata" / "*.npz")
MODEL_PATH = (
    REPO_ROOT
    / "pretrained_models"
    / "m6a"
    / "curlcake_json"
    / "curlcake_DRACH_2244test_final_model.json"
)
RUN_EXAMPLE = REPO_ROOT / "run_example.sh"


def _require_binaries() -> None:
    """Skip end-to-end tests when the external tools are not installed."""
    missing = [name for name in ("minimap2", "samtools") if not shutil.which(name)]
    if missing:
        pytest.skip(f"Required tools not on PATH: {', '.join(missing)}")


def _run_pipeline(batch_size: int) -> None:
    """Execute run_example.sh with a specific batch size, clean state."""
    cmd = ["bash", str(RUN_EXAMPLE), "--clean", "--batch", str(batch_size)]
    result = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        pytest.fail(
            f"run_example.sh failed (batch={batch_size}):\n"
            f"--- stdout ---\n{result.stdout}\n"
            f"--- stderr ---\n{result.stderr}"
        )


def _load_npz_index() -> Dict[Tuple[str, int], dict]:
    """Build (chromosome, 1-based pos) -> feature-row lookup across all NPZ."""
    index: Dict[Tuple[str, int], dict] = {}
    npz_files = sorted(glob.glob(NPZ_GLOB, recursive=True))
    assert npz_files, f"No NPZ feature files found matching {NPZ_GLOB}"

    for npz_path in npz_files:
        data = np.load(npz_path, allow_pickle=True)
        X = csr_matrix(
            (data["data"], data["indices"], data["indptr"]),
            shape=tuple(data["shape"]),
        ).toarray()
        chrom = str(data["chromosome"])
        strand = str(data["strand"])
        loci = np.asarray(data["loci"], dtype=np.int64)
        depth = np.asarray(data["depth"], dtype=np.int64)

        assert len(loci) == X.shape[0] == len(depth), (
            f"NPZ row count inconsistency in {npz_path}: "
            f"X.rows={X.shape[0]} loci={len(loci)} depth={len(depth)}"
        )

        for row_i, (pos, dep) in enumerate(zip(loci.tolist(), depth.tolist())):
            key = (chrom, int(pos))
            assert key not in index, (
                f"Duplicate (chrom, pos)={key}: appears in both "
                f"{index[key]['npz']} and {npz_path}"
            )
            index[key] = {
                "feat": X[row_i],
                "strand": strand,
                "depth": int(dep),
                "npz": npz_path,
                "row_in_npz": row_i,
            }
    return index


def _verify_alignment() -> None:
    """Assert every prediction row matches the NPZ-indexed feature at that pos."""
    assert PRED_FILE.is_file(), f"Prediction file not found: {PRED_FILE}"
    df = pd.read_csv(PRED_FILE, sep="\t")
    assert list(df.columns) == ["trans", "pos", "strand", "depth", "y_pred", "y_test"], (
        f"Unexpected prediction columns: {list(df.columns)}"
    )
    assert len(df) > 0, "Prediction file has no data rows"

    npz_index = _load_npz_index()
    assert len(df) == len(npz_index), (
        f"Row-count mismatch: prediction file has {len(df)} rows, "
        f"NPZ index has {len(npz_index)} (chrom, pos) entries"
    )

    model = xgb.XGBRegressor()
    model.load_model(str(MODEL_PATH))

    for idx, row in df.iterrows():
        key = (row["trans"], int(row["pos"]))
        assert key in npz_index, (
            f"Row {idx}: (trans, pos)={key} in prediction file but not in any NPZ"
        )
        info = npz_index[key]
        assert info["strand"] == row["strand"], (
            f"Row {idx} at {key}: strand pred='{row['strand']}' vs "
            f"NPZ '{info['strand']}' (from {info['npz']})"
        )
        assert info["depth"] == int(row["depth"]), (
            f"Row {idx} at {key}: depth pred={row['depth']} vs "
            f"NPZ {info['depth']} (from {info['npz']})"
        )
        y_pred_file = float(row["y_pred"])
        y_pred_indep = float(np.clip(model.predict(info["feat"][None, :])[0], 0, 1))
        assert np.isclose(y_pred_file, y_pred_indep, atol=1e-6), (
            f"Row {idx} at {key}: y_pred mismatch — file={y_pred_file:.6f} "
            f"independent re-prediction={y_pred_indep:.6f} (from {info['npz']})"
        )


@pytest.mark.parametrize(
    "batch_size, label",
    [
        (100, "single_batch_default"),
        (5, "multi_batch_forced_split"),
    ],
    ids=["default_100", "forced_5"],
)
def test_prediction_rows_align_with_feature_positions(batch_size, label):
    """
    Every row in modification_pred.txt must pair the correct NPZ feature
    row with the correct (trans, pos, strand, depth). Runs the full
    example pipeline end-to-end, then re-predicts each position in
    isolation and diffs the result.
    """
    _require_binaries()
    _run_pipeline(batch_size=batch_size)
    _verify_alignment()


@pytest.mark.parametrize(
    "feature_set,context_size",
    [("full", 5), ("qv-stats", 5), ("qv-cov-coskew", 5), ("cov-coskew", 5),
     ("qv-cov-coskew", 10)],
)
def test_selected_prediction_rows_keep_original_locus_metadata(
    tmp_path, feature_set, context_size
):
    """Filtering feature columns must not disturb row-to-position alignment."""
    from mars.model.feature_sets import (
        expected_full_features, get_feature_slice, selected_feature_count
    )
    from mars.model.predict import process_file

    width = expected_full_features(context_size)
    X = np.zeros((3, width), dtype=np.float32)
    X[0, :] = np.arange(width, dtype=np.float32) % 11
    X[1, :] = np.arange(width, dtype=np.float32) % 7
    X[2, :] = np.arange(width, dtype=np.float32) % 5
    sparse = csr_matrix(X)

    folder = tmp_path / "merge_20_percent_vs_80_percent" / "feature" / "chrA" / "forward" / "Xdata"
    folder.mkdir(parents=True)
    file = folder / "X_1.npz"
    np.savez(
        file, data=sparse.data, indices=sparse.indices, indptr=sparse.indptr,
        shape=sparse.shape, chromosome="chrA", strand="+",
        loci=np.array([12, 45, 80]), depth=np.array([8, 9, 10]),
    )

    actual = process_file(str(file), feature_set=feature_set, context_size=context_size)
    assert actual is not None
    X_selected, chromosomes, loci, strands, depths, labels = actual
    assert X_selected.shape == (3, selected_feature_count(feature_set, context_size))
    np.testing.assert_array_equal(
        X_selected.toarray(), X[:, get_feature_slice(feature_set, context_size)]
    )
    assert list(chromosomes) == ["chrA"] * 3
    assert list(loci) == [12, 45, 80]
    assert list(strands) == ["+"] * 3
    assert list(depths) == [8, 9, 10]
    np.testing.assert_allclose(labels, 0.2)


def test_prediction_uses_model_sidecar_for_compact_columns(tmp_path, monkeypatch):
    """Round-trip custom model + metadata through prediction CLI and check rows."""
    import json
    from mars.model import predict
    from mars.model.feature_sets import expected_full_features, get_feature_slice

    context_size = 5
    feature_set = "cov-coskew"  # non-prefix columns; checks correct offset
    total = expected_full_features(context_size)
    selected = get_feature_slice(feature_set, context_size)
    rng = np.random.default_rng(7)
    X = rng.random((4, total), dtype=np.float32)
    X[:, selected] += np.arange(4, dtype=np.float32)[:, None]
    Y = np.array([0.05, 0.3, 0.7, 0.95], dtype=np.float32)

    model = xgb.XGBRegressor(
        objective="reg:squarederror", n_estimators=4,
        max_depth=2, n_jobs=1, random_state=42,
    )
    model.fit(X[:, selected], Y)
    model_file = tmp_path / "compact_model.json"
    model.save_model(str(model_file))
    metadata = {
        "context_size": context_size, "feature_set": feature_set,
        "n_features": selected.stop - selected.start,
    }
    (tmp_path / "compact_model.json.meta.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )

    data_root = tmp_path / "sample"
    folder = data_root / "feature" / "chrA" / "forward" / "Xdata"
    folder.mkdir(parents=True)
    sparse = csr_matrix(X)
    np.savez(
        folder / "X_1.npz", data=sparse.data, indices=sparse.indices,
        indptr=sparse.indptr, shape=sparse.shape,
        chromosome="chrA", strand="+",
        loci=np.array([101, 102, 103, 104]), depth=np.array([10, 20, 30, 40]),
    )

    # Sequential pool makes this a focused deterministic test, not a process test.
    class LocalPool:
        def __init__(self, workers):
            self.workers = workers
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def imap_unordered(self, fn, files):
            return map(fn, files)

    monkeypatch.setattr(predict, "Pool", LocalPool)
    output = tmp_path / "predictions.tsv"
    predict.main([
        "-i", str(data_root), "-model", str(model_file),
        "--num_workers", "1", "-o", str(output)
    ])
    df = pd.read_csv(output, sep="\t")
    assert list(df.columns) == ["trans", "pos", "strand", "depth", "y_pred", "y_test"]
    assert list(df["trans"]) == ["chrA"] * 4
    assert list(df["pos"]) == [101, 102, 103, 104]
    assert list(df["depth"]) == [10, 20, 30, 40]
    assert list(df["strand"]) == ["+"] * 4
    expected = np.clip(model.predict(X[:, selected]), 0, 1)
    np.testing.assert_allclose(df["y_pred"].to_numpy(), expected, atol=1e-6)
    np.testing.assert_array_equal(df["y_test"].to_numpy(), np.zeros(4))

    # An explicit feature-set conflict must fail before any prediction starts.
    with pytest.raises(ValueError, match="conflicts with model metadata"):
        predict.main([
            "-i", str(data_root), "-model", str(model_file),
            "--feature-set", "full", "--num_workers", "1", "-o", str(output)
        ])
