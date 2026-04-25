"""
Download and materialize external observational benchmark assets.

This script currently supports:

- Pathfinder from the official sparsebn repository (continuous, exact graph)
- Selected CSuite observational benchmarks from the official release archives

For each dataset it writes:

- ``data/<dataset>.csv``
- ``config/ground_truth/<dataset>.json``
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "cat_chain": {
        "source_kind": "csuite_zip",
        "zip_url": "https://github.com/microsoft/csuite/releases/download/v0.1/csuite_cat_chain.zip",
        "data_path": "data/cat_chain.csv",
        "ground_truth_path": "config/ground_truth/cat_chain.json",
        "truth_type": "exact_bn_sem",
        "data_modality": "discrete",
    },
    "cat_collider": {
        "source_kind": "csuite_zip",
        "zip_url": "https://github.com/microsoft/csuite/releases/download/v0.1/csuite_cat_collider.zip",
        "data_path": "data/cat_collider.csv",
        "ground_truth_path": "config/ground_truth/cat_collider.json",
        "truth_type": "exact_bn_sem",
        "data_modality": "discrete",
    },
    "pathfinder": {
        "source_kind": "pathfinder_rda",
        "rda_url": "https://raw.githubusercontent.com/itsrainingdata/sparsebn/master/data/pathfinder.rda",
        "data_path": "data/pathfinder.csv",
        "ground_truth_path": "config/ground_truth/pathfinder.json",
        "truth_type": "exact_bn_sem",
        "data_modality": "continuous",
    },
    "lingauss": {
        "source_kind": "csuite_zip",
        "zip_url": "https://github.com/microsoft/csuite/releases/download/v0.1/csuite_lingauss.zip",
        "data_path": "data/lingauss.csv",
        "ground_truth_path": "config/ground_truth/lingauss.json",
        "truth_type": "exact_bn_sem",
        "data_modality": "continuous",
    },
    "linexp": {
        "source_kind": "csuite_zip",
        "zip_url": "https://github.com/microsoft/csuite/releases/download/v0.1/csuite_linexp.zip",
        "data_path": "data/linexp.csv",
        "ground_truth_path": "config/ground_truth/linexp.json",
        "truth_type": "exact_bn_sem",
        "data_modality": "continuous",
    },
    "nonlingauss": {
        "source_kind": "csuite_zip",
        "zip_url": "https://github.com/microsoft/csuite/releases/download/v0.1/csuite_nonlingauss.zip",
        "data_path": "data/nonlingauss.csv",
        "ground_truth_path": "config/ground_truth/nonlingauss.json",
        "truth_type": "exact_bn_sem",
        "data_modality": "continuous",
    },
    "large_backdoor": {
        "source_kind": "csuite_zip",
        "zip_url": "https://github.com/microsoft/csuite/releases/download/v0.1/csuite_large_backdoor.zip",
        "data_path": "data/large_backdoor.csv",
        "ground_truth_path": "config/ground_truth/large_backdoor.json",
        "truth_type": "exact_bn_sem",
        "data_modality": "continuous",
    },
}


def _download_bytes(url: str) -> bytes:
    with urllib.request.urlopen(url) as response:
        return response.read()


def _write_ground_truth(
    *,
    dataset_name: str,
    nodes: list[str],
    directed_edges: list[list[str]],
    source_url: str,
    truth_type: str,
    output_path: str,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_name": dataset_name,
        "nodes": nodes,
        "graph_type": "dag",
        "directed_edges": directed_edges,
        "undirected_edges": [],
        "dag_edges": directed_edges,
        "truth_type": truth_type,
        "source_url": source_url,
    }
    path.write_text(json.dumps(payload, indent=2))


def _materialize_pathfinder(
    dataset_name: str,
    spec: dict[str, Any],
) -> None:
    try:
        import rdata
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The optional dependency 'rdata' is required to import the official Pathfinder .rda asset."
        ) from exc

    payload_bytes = _download_bytes(str(spec["rda_url"]))
    with tempfile.NamedTemporaryFile(suffix=".rda", delete=False) as handle:
        handle.write(payload_bytes)
        temp_path = handle.name

    contents = rdata.read_rda(temp_path)
    benchmark = contents[str(dataset_name)]
    raw_data = benchmark["data"]
    raw_dag = benchmark["dag"]

    data = pd.DataFrame(raw_data).copy()
    data.columns = [str(column) for column in data.columns]
    data_path = Path(str(spec["data_path"]))
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(data_path, index=False)

    nodes = [str(node) for node in raw_dag.keys()]
    directed_edges: list[list[str]] = []
    for child_name, parent_indices in raw_dag.items():
        child = str(child_name)
        for parent_index in np.asarray(parent_indices, dtype=int).tolist():
            if parent_index <= 0 or parent_index > len(nodes):
                raise ValueError(
                    f"Unexpected parent index {parent_index} in Pathfinder DAG for child {child}."
                )
            parent = nodes[parent_index - 1]
            directed_edges.append([parent, child])

    _write_ground_truth(
        dataset_name=dataset_name,
        nodes=nodes,
        directed_edges=directed_edges,
        source_url=str(spec["rda_url"]),
        truth_type=str(spec["truth_type"]),
        output_path=str(spec["ground_truth_path"]),
    )
    print(
        f"[ok] wrote {dataset_name}: data={data_path} shape={data.shape} "
        f"truth={spec['ground_truth_path']}"
    )


def _materialize_csuite(
    dataset_name: str,
    spec: dict[str, Any],
) -> None:
    payload_bytes = _download_bytes(str(spec["zip_url"]))
    with zipfile.ZipFile(io.BytesIO(payload_bytes)) as archive:
        variables = json.loads(archive.read("variables.json").decode("utf-8"))
        variable_names = [str(item["name"]) for item in variables.get("variables", [])]
        if not variable_names:
            raise ValueError(f"Could not find variable names in CSuite asset for {dataset_name}.")

        observational_parts: list[pd.DataFrame] = []
        for member_name in ("train.csv", "val.csv", "test.csv"):
            with archive.open(member_name) as handle:
                frame = pd.read_csv(handle, header=None, names=variable_names)
            observational_parts.append(frame)
        data = pd.concat(observational_parts, ignore_index=True)

        with archive.open("adj_matrix.csv") as handle:
            adjacency = pd.read_csv(handle, header=None)
        if adjacency.shape != (len(variable_names), len(variable_names)):
            raise ValueError(
                f"Adjacency matrix shape {adjacency.shape} does not match variable count "
                f"{len(variable_names)} for {dataset_name}."
            )

    data_path = Path(str(spec["data_path"]))
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(data_path, index=False)

    directed_edges = [
        [variable_names[row_idx], variable_names[col_idx]]
        for row_idx in range(adjacency.shape[0])
        for col_idx in range(adjacency.shape[1])
        if row_idx != col_idx and float(adjacency.iat[row_idx, col_idx]) != 0.0
    ]

    _write_ground_truth(
        dataset_name=dataset_name,
        nodes=variable_names,
        directed_edges=directed_edges,
        source_url=str(spec["zip_url"]),
        truth_type=str(spec["truth_type"]),
        output_path=str(spec["ground_truth_path"]),
    )
    print(
        f"[ok] wrote {dataset_name}: data={data_path} shape={data.shape} "
        f"truth={spec['ground_truth_path']}"
    )


def materialize_benchmark(dataset_name: str) -> None:
    spec = BENCHMARK_SPECS[dataset_name]
    source_kind = str(spec["source_kind"])
    if source_kind == "pathfinder_rda":
        _materialize_pathfinder(dataset_name, spec)
        return
    if source_kind == "csuite_zip":
        _materialize_csuite(dataset_name, spec)
        return
    raise ValueError(f"Unsupported source_kind={source_kind!r} for dataset {dataset_name}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download external observational benchmark assets.")
    parser.add_argument(
        "--datasets",
        default="cat_chain,cat_collider,pathfinder,lingauss,linexp,nonlingauss,large_backdoor",
        help="Comma-separated benchmark names to materialize.",
    )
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
        materialize_benchmark(dataset_name)


if __name__ == "__main__":
    main()
