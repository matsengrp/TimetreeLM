"""Bridge to PhyloDeep published benchmarks and isolated live evaluator.

Reads PhyloDeep's published Fig_3 / Supp_Table_5 datasets (cleaning Excel UTF-7
column/value artifacts) and runs batched live PhyloDeep CNN-CBLV / FFNN-SS
inference via a single subprocess call into the isolated PhyloDeep venv so that
timetreelm core has zero TensorFlow/ete3 dependency.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_PHYLODEEP_REPO = Path.home() / "local" / "src" / "phylodeep"
DEFAULT_PHYLODEEP_PYTHON = DEFAULT_PHYLODEEP_REPO / ".venv" / "bin" / "python"

_PHYLODEEP_WORKER_CODE = r"""
import json, os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from ete3 import Tree

from phylodeep import BD, BDEI, BDSS, BD_VS_BDEI_VS_BDSS, FULL, SUMSTATS, MODEL2PARAMS, MODEL2PROBS
from phylodeep.encoding import encode_into_most_recent, encode_into_summary_statistics
from phylodeep.model_load import model_load_cnn, model_scale_load_ffnn
from phylodeep.tree_utilities import LARGE, rescaler

with open(sys.argv[1]) as f:
    payload = json.load(f)

newicks = payload["newicks"]
sampling_probas = payload["sampling_probas"]
run_models = payload.get("param_models", ["BD", "BDEI", "BDSS"])
representations = payload.get("representations", ["CNN_FULL_TREE", "FFNN_SUMSTATS"])

# Pre-encode all trees once per representation.
encoded = {}
rescales = {}
for rep in representations:
    enc_list = []
    rf_list = []
    for nwk, sp in zip(newicks, sampling_probas):
        tre = Tree(nwk, format=1)
        if rep == FULL:
            df_enc, rf = encode_into_most_recent(tre, float(sp))
        else:
            df_enc, rf = encode_into_summary_statistics(tre, float(sp))
        enc_list.append(df_enc)
        rf_list.append(float(rf))
    encoded[rep] = pd.concat(enc_list, ignore_index=True)
    rescales[rep] = np.array(rf_list, dtype=np.float64)

out = {"model_selection": {}, "params": {}}

for rep in representations:
    X = encoded[rep]
    rf = rescales[rep]

    # 1. 3-way model selection (BD_vs_BDEI_vs_BDSS, LARGE)
    if rep == FULL:
        clf = model_load_cnn(LARGE, BD_VS_BDEI_VS_BDSS)
        probs = clf.predict(X, verbose=0)
    else:
        clf, scaler = model_scale_load_ffnn(LARGE, BD_VS_BDEI_VS_BDSS)
        probs = clf.predict(scaler.transform(X), verbose=0)
    # Columns order is [BDEI, BD, BDSS]
    out["model_selection"][rep] = {
        "columns": list(MODEL2PROBS[BD_VS_BDEI_VS_BDSS]),
        "probs": probs.astype(float).tolist(),
    }

    # 2. Parameter inference under requested models
    out["params"][rep] = {}
    for m_name in run_models:
        if rep == FULL:
            reg = model_load_cnn(LARGE, m_name)
            raw_pred = pd.DataFrame(reg.predict(X, verbose=0), columns=MODEL2PARAMS[m_name])
        else:
            reg, scaler = model_scale_load_ffnn(LARGE, m_name)
            raw_pred = pd.DataFrame(
                reg.predict(scaler.transform(X), verbose=0), columns=MODEL2PARAMS[m_name]
            )
        # Apply per-tree rescaling to time-dependent columns (Infectious_period, Incubation_period).
        rescaled_rows = []
        for idx in range(len(raw_pred)):
            row_df = rescaler(raw_pred.iloc[[idx]].copy(), rf[idx])
            rescaled_rows.append(row_df.iloc[0].to_dict())
        out["params"][rep][m_name] = rescaled_rows

with open(sys.argv[2], "w") as f:
    json.dump(out, f)
"""


def _clean_phylodeep_float(val: Any) -> Any:
    """Clean Excel UTF-7 artifacts like '+AC0-' and truncated '1.000000000000000000e'."""
    if not isinstance(val, str):
        return val
    s = val.strip().replace("+AC0-", "-")
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?[eE]", s):
        s = s[:-1]
    try:
        return float(s)
    except ValueError:
        return s


def read_phylodeep_csv(path: str | Path) -> pd.DataFrame:
    """Read a PhyloDeep publication CSV(.gz) cleaning UTF-7 column and float glitches."""
    df = pd.read_csv(path)
    df.columns = [c.replace("+AF8-", "_").strip() for c in df.columns]
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            cleaned = [_clean_phylodeep_float(v) for v in df[col].tolist()]
            if all(isinstance(v, (int, float)) for v in cleaned):
                df[col] = np.asarray(cleaned, dtype=np.float64)
            else:
                df[col] = cleaned
    return df


def load_fig3_benchmark(
    phylodeep_repo: Path = DEFAULT_PHYLODEEP_REPO,
) -> dict[str, dict[str, Any]]:
    """Load PhyloDeep's published Fig_3 300-tree benchmark (100/model, n in [200, 500]).

    Returns a dict keyed by 'BD', 'BDEI', 'BDSS', each containing:
        - 'newicks': list[str] of length 100
        - 'target': cleaned pd.DataFrame of true parameters
        - 'BEAST2': cleaned pd.DataFrame of BEAST2 predictions
        - 'CNN_CBLV': cleaned pd.DataFrame of published CNN-CBLV predictions
        - 'FFNN_SS': cleaned pd.DataFrame of published FFNN-SS predictions
    """
    fig3 = phylodeep_repo / "data_publication" / "Fig_3"
    result: dict[str, dict[str, Any]] = {}
    for model_name in ("BD", "BDEI", "BDSS"):
        nwk_path = fig3 / "test_trees" / f"{model_name}_large_100.nwk.gz"
        with gzip.open(nwk_path, "rt") as f:
            newicks = [line.strip() for line in f if line.strip()]
        pred_dir = fig3 / "predicted_values" / f"{model_name}_large"
        entry: dict[str, Any] = {
            "newicks": newicks,
            "target": read_phylodeep_csv(pred_dir / "TARGET.csv.gz"),
            "BEAST2": read_phylodeep_csv(pred_dir / "BEAST2.csv.gz"),
            "CNN_CBLV": read_phylodeep_csv(pred_dir / "CNN_CBLV.csv.gz"),
            "FFNN_SS": read_phylodeep_csv(pred_dir / "FFNN_SS.csv.gz"),
        }
        assert len(newicks) == len(entry["target"]) == 100
        result[model_name] = entry
    return result


def load_supp_table5_model_selection(
    phylodeep_repo: Path = DEFAULT_PHYLODEEP_REPO,
) -> dict[str, pd.DataFrame]:
    """Load PhyloDeep's published 300-tree LARGE model-selection CSVs (CNN-CBLV, FFNN-SS)."""
    st5 = phylodeep_repo / "data_publication" / "Supp_Table_5"
    out: dict[str, pd.DataFrame] = {}
    for method in ("CNN_CBLV", "FFNN_SS"):
        p = (
            st5
            / method
            / "large_trees"
            / "100_trees_per_model"
            / f"BD_BDEI_BDSS_model_selection_300_{method}.csv.gz"
        )
        out[method] = read_phylodeep_csv(p)
    return out


def run_live_phylodeep_batch(
    newicks: list[str],
    sampling_probas: list[float] | np.ndarray,
    *,
    param_models: tuple[str, ...] = ("BD", "BDEI", "BDSS"),
    representations: tuple[str, ...] = ("CNN_FULL_TREE", "FFNN_SUMSTATS"),
    phylodeep_python: Path = DEFAULT_PHYLODEEP_PYTHON,
) -> dict[str, Any]:
    """Run live PhyloDeep modeldeep + paramdeep in batch via the isolated venv."""
    if not phylodeep_python.exists():
        raise FileNotFoundError(
            f"Isolated PhyloDeep Python not found at {phylodeep_python}"
        )
    payload = {
        "newicks": list(newicks),
        "sampling_probas": [float(p) for p in sampling_probas],
        "param_models": list(param_models),
        "representations": list(representations),
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "in.json"
        out_path = Path(tmpdir) / "out.json"
        in_path.write_text(json.dumps(payload))
        subprocess.run(
            [
                str(phylodeep_python),
                "-c",
                _PHYLODEEP_WORKER_CODE,
                str(in_path),
                str(out_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"},
        )
        return json.loads(out_path.read_text())
