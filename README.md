# Causal Selection Training

This repository provides a standalone, modular pipeline for benchmarking causal discovery algorithms, tuning them with OCT, and training algorithm-selection models from the resulting artifacts.

The bundle is self-contained enough to be moved into a separate GitHub repository:

- `selection_training/`: modular Python package for score calibration and retrieval-model training
- `config/`: benchmark registry, OCT grids, algorithm catalog, and ground-truth files
- `data/`: copied benchmark datasets
- `docs/`: copied experiment report
- `tests/`: standalone smoke tests for the training pipeline
- `runs/` and `output/`: local artifact directories generated during benchmarking and training, ignored by Git

## Installation

From the repo root:

```bash
pip install -r requirements.txt
```

If you prefer package-style installation instead:

```bash
pip install .
```

After installation, you can run the CLI with:

```bash
python -m selection_training.cli --help
```

## What This Bundle Does

There are now two supported flows:

1. Train from existing benchmark artifacts.
2. Generate new benchmark artifacts by running causal discovery algorithms with OCT-based hyperparameter tuning, then train selection models from those fresh artifacts.

When training from artifacts, each dataset entry in the manifest must resolve to a directory containing:

- `comparison_table.csv`
- `metadata_features_table.csv`
- `graph_metrics_table.csv`
- `normalized_features.json`

In a fresh clone, no benchmark artifacts are expected to be checked into Git. Generate them locally with `benchmark-run`, or point `--manifest` at an existing artifact bundle you produced earlier.

## Artifact Policy

This repo treats benchmark outputs as generated data:

- `runs/` is the default home for benchmark and training outputs
- `output/` is reserved for optional local artifact snapshots if you want a second working area
- both directories are ignored by Git

That keeps the repository small and makes the expected workflow explicit: first generate artifacts, then train selection models from the returned manifest.

## OCT-Tuned Benchmark Runs

Run from this folder root. In a fresh clone, the first step is mandatory because training commands require a manifest from a completed benchmark run:

```bash
python -m selection_training.cli benchmark-run \
  --output-root runs/benchmark_runs
```

This command:

- loads benchmarks from `config/benchmark_registry.json`
- loads supported algorithms from `config/algorithms_catalog.json`
- expands the OCT search grid from `config/oct_grid.json`
- tunes each algorithm with OCT
- fits the selected best config on the full dataset
- evaluates against ground truth
- writes per-dataset training artifacts plus `output_manifest.json`

The returned `output_manifest.json` can be fed directly into the training commands with `--manifest`.

## Quick Start

Run from this folder root:

```bash
python -m selection_training.cli benchmark-run \
  --output-root runs/benchmark_runs

python -m selection_training.cli score-calibration \
  --manifest runs/benchmark_runs/<timestamp>/output_manifest.json \
  --output-root runs/score_calibration

python -m selection_training.cli retrieval-training \
  --manifest runs/benchmark_runs/<timestamp>/output_manifest.json \
  --output-root runs/retrieval_training
```

The `benchmark-run` command prints the exact manifest path it created. Reuse that path for `score-calibration` and `retrieval-training`.

The reference report for the copied experiment is at `docs/discrete_pairwise_lite_report.md`.
It is historical documentation from the source repo, so some example artifact paths inside the report still point to the original `output/...` layout.

## Bundled Discrete Benchmark Split

The bundled bnlearn-style discrete suite is split into training, evaluation, and external-reference sets through `config/benchmark_registry.json`.

- Discrete training includes `alarm`, `child`, `insurance`, `mildew`, `hailfinder`, `water`, `barley`, `hepar2`, `win95pts`, `pathfinder_discrete`, `andes`, and `pigs`.
- Discrete evaluation includes `cancer`, `earthquake`, `asia`, `survey`, `cat_chain`, `cat_collider`, `munin_1`, `diabetes`, `link`, `munin_full`, `munin_2`, `munin_3`, and `munin_4`.
- External evaluation remains `sachs`, which is treated as a real-reference dataset rather than an exact-DAG training benchmark.

The helper script `data/download_bnlearn_benchmark_suite.py` now covers the full official discrete bnlearn family represented by this repository layout.

## Adding New Benchmarks

This repo is designed so new benchmark datasets can be added without changing the training code.

### What a benchmark needs

Each benchmark should have:

- a tabular dataset file under `data/`
- a ground-truth graph file under `config/ground_truth/`
- a registry entry in `config/benchmark_registry.json`

### Step-by-step

1. Add the dataset file.

Put the dataset under `data/`, for example:

```text
data/my_new_dataset.csv
```

2. Add the ground truth graph.

Create a matching JSON file under `config/ground_truth/`, for example:

```text
config/ground_truth/my_new_dataset.json
```

The filename stem should match the dataset name used in the registry.

The current pipeline expects a graph specification compatible with the existing benchmark files, including:

- `dataset_name`
- `nodes`
- `graph_type`
- `directed_edges`
- optionally `undirected_edges`
- optionally `dag_edges`

3. Register the benchmark.

Add a record to `config/benchmark_registry.json` with:

- `dataset_name`
- `data_path`
- `ground_truth_path`
- `data_modality`
- `truth_type`
- split flags such as `enabled_for_discrete_train`, `enabled_for_discrete_eval`, `enabled_for_external_eval`

### Split flags matter

The registry does more than list datasets. It tells the training pipeline how to use them.

- Use `enabled_for_discrete_train: true` for exact-ground-truth discrete datasets you want in the training pool.
- Use `enabled_for_discrete_eval: true` for exact-ground-truth discrete datasets you want held out for evaluation.
- Use `enabled_for_external_eval: true` for external or real-reference datasets you want evaluated separately.

If a dataset has no usable ground truth, it can still be run for discovery experiments, but it will not contribute supervised labels for the selection model.

### Sanity checks before training

Before adding many datasets at once, validate one first:

```bash
python -m selection_training.cli benchmark-run \
  --benchmarks my_new_dataset \
  --output-root runs/benchmark_runs
```

Then inspect:

- `comparison_table.csv`
- `selected_oct_configs.json`
- `oct_ranked_results.json`
- `summary.txt`
- `output_manifest.json`

If those look correct, the dataset is ready for large-scale runs.

## Adding New Algorithms

New algorithms are plugged in through a small adapter layer plus config files. The training pipeline itself does not need to be rewritten.

### What an algorithm needs

Each new algorithm should have:

- an adapter class under `selection_training/discovery/adapters/`
- a catalog entry in `config/algorithms_catalog.json`
- an OCT search space in `config/oct_grid.json`
- optionally manual suitability weights in `config/algorithm_score_profiles.json`

### Step-by-step

1. Implement the adapter.

Create a new adapter class under `selection_training/discovery/adapters/`.

The class should:

- inherit from `BaseDiscoveryAlgorithm`
- accept `name` and `hyperparams`
- implement `run(df: pd.DataFrame) -> CausalGraphResult`

The return value should include:

- `algorithm_name`
- `adj_matrix`
- `nodes`
- `graph_type`
- optional `extra_info`

Supported graph types in the current runtime are primarily:

- `dag`
- `cpdag`
- `pag`
- `skeleton`

2. Register the adapter in the algorithm catalog.

Add an entry to `config/algorithms_catalog.json` with:

- `adapter`: Python import path in `<module>:<ClassName>` format
- `library`
- `description`
- `output_graph_type`
- default `hyperparams`

Example shape:

```json
{
  "MyAlgorithm": {
    "adapter": "selection_training.discovery.adapters.my_adapter:MyAlgorithm",
    "library": "my_library",
    "description": "Short description",
    "output_graph_type": "dag",
    "hyperparams": {
      "alpha": 0.01
    }
  }
}
```

3. Define the OCT search space.

Add the algorithm to `config/oct_grid.json`.

This controls which hyperparameter combinations OCT will try. Keep the first version small. A narrow, defensible grid is better than a huge expensive one.

4. Optionally define manual score weights.

If you want the heuristic/manual scoring baseline to include the new algorithm, add weights for it to `config/algorithm_score_profiles.json`.

If you skip this, the algorithm can still be discovered and tuned, but the manual suitability baseline will not know how to score it well.

### Practical guidance for adapters

- Start from the simplest adapter that works on one benchmark.
- Make sure the algorithm can run repeatedly inside cross-validation, because OCT will call it many times.
- Keep hyperparameters JSON-serializable.
- Put backend-specific details in `extra_info`, not in the core training code.
- If the backend has fragile dependencies, fail with a clear import error in the adapter.

### Sanity checks before large runs

Validate one algorithm on one benchmark first:

```bash
python -m selection_training.cli benchmark-run \
  --benchmarks cancer \
  --algorithms MyAlgorithm \
  --output-root runs/benchmark_runs
```

Check that:

- `selected_oct_configs.json` contains the algorithm
- `run_records.json` shows successful full-data execution
- `comparison_table.csv` contains evaluated metrics
- `output_manifest.json` includes the benchmark path you want to train from

Once that works, include it in larger benchmark sweeps and downstream selection-model training.

## Future Repo Extraction

If you move this folder into a new repository, keep the top-level layout unchanged. The registry uses repo-root-relative paths like `data/...` and `config/...`, and generated manifests will typically point at `runs/...` paths under that same repo root.
