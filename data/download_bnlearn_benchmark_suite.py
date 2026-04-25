"""
Download and materialize a static observational bnlearn benchmark suite.

The script fetches official bnlearn BIF files, parses the exact DAG with
pgmpy, samples observational data for exact BN benchmarks, and writes:

- ``data/<dataset>.csv``
- ``config/ground_truth/<dataset>.json``

It also supports generating a reference-graph JSON for an existing local
dataset when the benchmark is treated as a real/reference dataset.
"""

from __future__ import annotations

import argparse
import gzip
import json
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from pgmpy.readwrite import BIFReader
from pgmpy.sampling import BayesianModelSampling


BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "cancer": {
        "bif_url": "https://www.bnlearn.com/bnrepository/cancer/cancer.bif.gz",
        "data_path": "data/cancer.csv",
        "ground_truth_path": "config/ground_truth/cancer.json",
        "sample_size": 5000,
        "truth_type": "exact_bn_sem",
    },
    "earthquake": {
        "bif_url": "https://www.bnlearn.com/bnrepository/earthquake/earthquake.bif.gz",
        "data_path": "data/earthquake.csv",
        "ground_truth_path": "config/ground_truth/earthquake.json",
        "sample_size": 5000,
        "truth_type": "exact_bn_sem",
    },
    "asia": {
        "bif_url": "https://www.bnlearn.com/bnrepository/asia/asia.bif.gz",
        "data_path": "data/asia.csv",
        "ground_truth_path": "config/ground_truth/asia.json",
        "sample_size": 5000,
        "truth_type": "exact_bn_sem",
    },
    "survey": {
        "bif_url": "https://www.bnlearn.com/bnrepository/survey/survey.bif.gz",
        "data_path": "data/survey.csv",
        "ground_truth_path": "config/ground_truth/survey.json",
        "sample_size": 5000,
        "truth_type": "exact_bn_sem",
    },
    "insurance": {
        "bif_url": "https://www.bnlearn.com/bnrepository/insurance/insurance.bif.gz",
        "data_path": "data/insurance.csv",
        "ground_truth_path": "config/ground_truth/insurance.json",
        "sample_size": 5000,
        "truth_type": "exact_bn_sem",
    },
    "mildew": {
        "bif_url": "https://www.bnlearn.com/bnrepository/mildew/mildew.bif.gz",
        "data_path": "data/mildew.csv",
        "ground_truth_path": "config/ground_truth/mildew.json",
        "sample_size": 4000,
        "truth_type": "exact_bn_sem",
    },
    "hailfinder": {
        "bif_url": "https://www.bnlearn.com/bnrepository/hailfinder/hailfinder.bif.gz",
        "data_path": "data/hailfinder.csv",
        "ground_truth_path": "config/ground_truth/hailfinder.json",
        "sample_size": 5000,
        "truth_type": "exact_bn_sem",
    },
    "water": {
        "bif_url": "https://www.bnlearn.com/bnrepository/water/water.bif.gz",
        "data_path": "data/water.csv",
        "ground_truth_path": "config/ground_truth/water.json",
        "sample_size": 5000,
        "truth_type": "exact_bn_sem",
    },
    "barley": {
        "bif_url": "https://www.bnlearn.com/bnrepository/barley/barley.bif.gz",
        "data_path": "data/barley.csv",
        "ground_truth_path": "config/ground_truth/barley.json",
        "sample_size": 4000,
        "truth_type": "exact_bn_sem",
    },
    "hepar2": {
        "bif_url": "https://www.bnlearn.com/bnrepository/hepar2/hepar2.bif.gz",
        "data_path": "data/hepar2.csv",
        "ground_truth_path": "config/ground_truth/hepar2.json",
        "sample_size": 3000,
        "truth_type": "exact_bn_sem",
    },
    "win95pts": {
        "bif_url": "https://www.bnlearn.com/bnrepository/win95pts/win95pts.bif.gz",
        "data_path": "data/win95pts.csv",
        "ground_truth_path": "config/ground_truth/win95pts.json",
        "sample_size": 3000,
        "truth_type": "exact_bn_sem",
    },
    "pathfinder_discrete": {
        "bif_url": "https://www.bnlearn.com/bnrepository/pathfinder/pathfinder.bif.gz",
        "data_path": "data/pathfinder_discrete.csv",
        "ground_truth_path": "config/ground_truth/pathfinder_discrete.json",
        "sample_size": 1200,
        "truth_type": "exact_bn_sem",
    },
    "andes": {
        "bif_url": "https://www.bnlearn.com/bnrepository/andes/andes.bif.gz",
        "data_path": "data/andes.csv",
        "ground_truth_path": "config/ground_truth/andes.json",
        "sample_size": 2500,
        "truth_type": "exact_bn_sem",
    },
    "diabetes": {
        "bif_url": "https://www.bnlearn.com/bnrepository/diabetes/diabetes.bif.gz",
        "data_path": "data/diabetes.csv",
        "ground_truth_path": "config/ground_truth/diabetes.json",
        "sample_size": 2500,
        "truth_type": "exact_bn_sem",
    },
    "link": {
        "bif_url": "https://www.bnlearn.com/bnrepository/link/link.bif.gz",
        "data_path": "data/link.csv",
        "ground_truth_path": "config/ground_truth/link.json",
        "sample_size": 2000,
        "truth_type": "exact_bn_sem",
    },
    "munin_1": {
        "bif_url": "https://www.bnlearn.com/bnrepository/munin4/munin1.bif.gz",
        "data_path": "data/munin_1.csv",
        "ground_truth_path": "config/ground_truth/munin_1.json",
        "sample_size": 2500,
        "truth_type": "exact_bn_sem",
    },
    "pigs": {
        "bif_url": "https://www.bnlearn.com/bnrepository/pigs/pigs.bif.gz",
        "data_path": "data/pigs.csv",
        "ground_truth_path": "config/ground_truth/pigs.json",
        "sample_size": 2500,
        "truth_type": "exact_bn_sem",
    },
    "munin_full": {
        "bif_url": "https://www.bnlearn.com/bnrepository/munin/munin.bif.gz",
        "data_path": "data/munin_full.csv",
        "ground_truth_path": "config/ground_truth/munin_full.json",
        "sample_size": 1500,
        "truth_type": "exact_bn_sem",
    },
    "munin_2": {
        "bif_url": "https://www.bnlearn.com/bnrepository/munin4/munin2.bif.gz",
        "data_path": "data/munin_2.csv",
        "ground_truth_path": "config/ground_truth/munin_2.json",
        "sample_size": 1500,
        "truth_type": "exact_bn_sem",
    },
    "munin_3": {
        "bif_url": "https://www.bnlearn.com/bnrepository/munin4/munin3.bif.gz",
        "data_path": "data/munin_3.csv",
        "ground_truth_path": "config/ground_truth/munin_3.json",
        "sample_size": 1500,
        "truth_type": "exact_bn_sem",
    },
    "munin_4": {
        "bif_url": "https://www.bnlearn.com/bnrepository/munin4/munin4.bif.gz",
        "data_path": "data/munin_4.csv",
        "ground_truth_path": "config/ground_truth/munin_4.json",
        "sample_size": 1500,
        "truth_type": "exact_bn_sem",
    },
    "sachs": {
        "bif_url": "https://www.bnlearn.com/bnrepository/sachs/sachs.bif.gz",
        "data_path": "data/sachs.csv",
        "ground_truth_path": "config/ground_truth/sachs.json",
        "sample_size": None,
        "truth_type": "real_reference",
        "use_existing_dataset": True,
    },
}


def _download_text(url: str) -> str:
    with urllib.request.urlopen(url) as response:
        payload = response.read()
    return gzip.decompress(payload).decode("utf-8")


def _load_model_from_bif_url(url: str):
    bif_text = _download_text(url)
    with tempfile.NamedTemporaryFile("w", suffix=".bif", delete=False) as handle:
        handle.write(bif_text)
        temp_path = handle.name
    return BIFReader(temp_path).get_model()


def _encode_discrete_states(df: pd.DataFrame, model) -> pd.DataFrame:
    encoded = df.copy()
    for node in model.nodes():
        cpd = model.get_cpds(node)
        state_names = list(cpd.state_names.get(node, []))
        state_to_code = {str(state): idx for idx, state in enumerate(state_names)}
        encoded[node] = encoded[node].astype(str).map(state_to_code)
        encoded[node] = encoded[node].astype(int)
    return encoded


def _sample_observational_data(model, sample_size: int, random_seed: int) -> pd.DataFrame:
    sampler = BayesianModelSampling(model)
    sampled = sampler.forward_sample(
        size=int(sample_size),
        seed=int(random_seed),
        show_progress=False,
    )
    return _encode_discrete_states(sampled, model)


def _ground_truth_payload(dataset_name: str, model, source_url: str, truth_type: str) -> dict[str, Any]:
    edges = [[str(src), str(dst)] for src, dst in model.edges()]
    return {
        "dataset_name": dataset_name,
        "nodes": [str(node) for node in model.nodes()],
        "graph_type": "dag",
        "directed_edges": edges,
        "undirected_edges": [],
        "dag_edges": edges,
        "truth_type": truth_type,
        "source_url": source_url,
    }


def materialize_benchmark(
    dataset_name: str,
    spec: dict[str, Any],
    *,
    random_seed: int,
) -> None:
    model = _load_model_from_bif_url(str(spec["bif_url"]))

    ground_truth_path = Path(str(spec["ground_truth_path"]))
    ground_truth_path.parent.mkdir(parents=True, exist_ok=True)
    ground_truth_path.write_text(
        json.dumps(
            _ground_truth_payload(
                dataset_name=dataset_name,
                model=model,
                source_url=str(spec["bif_url"]),
                truth_type=str(spec["truth_type"]),
            ),
            indent=2,
        )
    )

    if spec.get("use_existing_dataset"):
        data_path = Path(str(spec["data_path"]))
        if not data_path.exists():
            raise FileNotFoundError(f"Expected existing dataset at {data_path}")
        print(f"[ok] wrote ground truth for existing dataset '{dataset_name}' -> {ground_truth_path}")
        return

    sampled = _sample_observational_data(
        model,
        sample_size=int(spec["sample_size"]),
        random_seed=int(random_seed),
    )
    data_path = Path(str(spec["data_path"]))
    data_path.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(data_path, index=False)
    print(f"[ok] wrote {dataset_name}: data={data_path} shape={sampled.shape} truth={ground_truth_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and materialize bnlearn benchmark assets.")
    parser.add_argument(
        "--datasets",
        default=(
            "cancer,earthquake,asia,survey,insurance,mildew,hailfinder,water,barley,"
            "hepar2,win95pts,pathfinder_discrete,andes,diabetes,link,munin_1,pigs,"
            "munin_full,munin_2,munin_3,munin_4,sachs"
        ),
        help="Comma-separated benchmark names to materialize.",
    )
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_names = [
        name.strip()
        for name in str(args.datasets).split(",")
        if name.strip()
    ]
    unknown = [name for name in dataset_names if name not in BENCHMARK_SPECS]
    if unknown:
        raise ValueError(f"Unknown benchmark names: {', '.join(sorted(unknown))}")

    for dataset_name in dataset_names:
        materialize_benchmark(
            dataset_name,
            BENCHMARK_SPECS[dataset_name],
            random_seed=int(args.random_seed),
        )


if __name__ == "__main__":
    main()
