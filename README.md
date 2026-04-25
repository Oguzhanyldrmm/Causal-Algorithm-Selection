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

## Background: How the Training Pipeline Works

The pipeline has two different kinds of supervision, and it is important not to mix them up:

- the benchmark `ground truth`, which is the reference causal graph stored under `config/ground_truth/`
- the training labels for the selector models, which are derived from benchmark results

For a concrete example, imagine one benchmark dataset such as `hepar2` and a candidate algorithm pool such as `GES`, `MMHC`, `BOSS`, and `GRaSP`.

### Step 1: OCT tunes each algorithm separately on each dataset

During `benchmark-run`, each algorithm is tuned independently on each dataset using the search space defined in `config/oct_grid.json`.

For example:

- `GES` is tuned only over the `GES` grid
- `MMHC` is tuned only over the `MMHC` grid
- `BOSS` is tuned only over the `BOSS` grid
- `GRaSP` is tuned only over the `GRaSP` grid

This OCT step does **not** choose hyperparameters by comparing candidate graphs to the benchmark ground-truth graph.
Instead, it scores each hyperparameter configuration by how useful the learned graph structure is for predictive Markov-blanket reconstruction inside cross-validation.

In short:

- OCT chooses the best hyperparameters for each algorithm on each dataset
- ground truth is not used yet for that hyperparameter choice

### Step 2: The best configuration is fit on the full dataset

After OCT picks the best hyperparameters for an algorithm on a dataset, that selected configuration is run again on the full dataset.

That produces one final discovered graph per `(dataset, algorithm)` pair.

### Step 3: The discovered graph is evaluated against benchmark ground truth

Now the pipeline loads the reference graph from `config/ground_truth/<dataset>.json` and compares the discovered graph against it.

This produces benchmark-quality metrics such as:

- `shd`
- `adjacency_f1`
- `directed_f1`
- `orientation_accuracy_on_recovered_edges`

These metrics are then combined into three target scores:

- `structural_score`
- `directed_score`
- `combined_score`

The important distinction is:

- the `ground truth` is the reference graph itself
- the `combined_score` is **not** ground truth
- the `combined_score` is a performance label derived from comparing an algorithm output to ground truth

So for one dataset, different algorithms share the same ground-truth graph, but each algorithm gets its own performance score.

### Step 4: Algorithms are ranked within each dataset

Once all algorithms have a `combined_score` for a dataset, they are ranked within that dataset.

That ranking becomes `actual_combined_rank`.

For example, if one dataset produces:

- `MMHC: combined_score = 0.78`
- `GES: combined_score = 0.61`
- `GRaSP: combined_score = 0.53`
- `BOSS: combined_score = 0.40`

then the derived benchmark labels are:

- `MMHC -> actual_combined_rank = 1`
- `GES -> actual_combined_rank = 2`
- `GRaSP -> actual_combined_rank = 3`
- `BOSS -> actual_combined_rank = 4`

This is the ranking that later selector models try to recover from dataset-level features.

### Step 5: Dataset features are extracted from the dataset itself

The selector models do not use the benchmark ground-truth graph as an input feature.

Instead, they use dataset descriptors extracted from the observed table, plus graph-style summary features computed from a lightweight proxy graph built from the data.

Examples include:

- `sample_to_feature_ratio`
- `avg_cardinality`
- `max_abs_correlation`
- `avg_clustering_coefficient`
- `num_connected_components`
- `modularity`

This is why the trained selector can later be applied to a new dataset that has no known ground-truth graph.

### Step 6: `score-calibration` learns to predict `combined_score`

The `score-calibration` command treats each `(dataset, algorithm)` row as a supervised training example.

The input is:

- normalized dataset features
- the algorithm identity

The target is:

- `combined_score`

By default, the repo fits a pooled elastic-net regression model that learns:

- shared feature weights across algorithms
- algorithm-specific bias offsets

Its job is to answer:

> Given only dataset-level features, what benchmark-quality score should we expect from each algorithm?

### Step 7: `retrieval-training` learns ranking-oriented models

The `retrieval-training` command compares several ranking-oriented selectors, including `pairwise_lite`.

The key point is that these models are still trained from benchmark labels derived earlier:

- `combined_score`
- `actual_combined_rank`
- top-k membership labels such as `actual_top3_member`

### Step 8: How `pairwise_lite` is trained

`pairwise_lite` does not directly train on the ground-truth graph.
It trains on pairwise preferences derived from `actual_combined_rank`.

For one dataset, suppose the benchmark ranking is:

- `MMHC = rank 1`
- `GES = rank 2`
- `BOSS = rank 3`

Then the training procedure creates pairwise examples such as:

- `(MMHC, GES) -> 1`
- `(GES, MMHC) -> 0`
- `(MMHC, BOSS) -> 1`
- `(BOSS, MMHC) -> 0`
- `(GES, BOSS) -> 1`
- `(BOSS, GES) -> 0`

The label means:

- `1`: the left algorithm performed better than the right algorithm on that dataset
- `0`: it did not

`pairwise_lite` uses a smaller feature set than the full pairwise ranker. By default it uses:

- `sample_to_feature_ratio`
- `max_abs_correlation`
- `avg_clustering_coefficient`
- `num_connected_components`
- `modularity`

These features still come from the dataset, not from the benchmark ground-truth graph.

The model then fits a logistic-regression objective over many such pairwise examples collected from the training benchmarks.

Its job is to answer:

> For a dataset with these feature values, is algorithm A more likely to outperform algorithm B?

At prediction time, the learned pairwise-lite coefficients are converted into one score per algorithm, and those scores are sorted to produce the final ranking for a new dataset.

### Worked example: mock `pairwise_lite` training data

The numbers below are illustrative only. They are not real benchmark outputs from this repository. The goal is to show how benchmark labels turn into `pairwise_lite` training data and then into ranking scores.

#### 1. Mock benchmark labels after `benchmark-run`

Suppose the benchmark stage has already produced the following rows for two training datasets. The dataset-level features are repeated for each algorithm on the same dataset, because they describe the dataset rather than the algorithm output.

| dataset | algorithm | sample_to_feature_ratio | max_abs_correlation | avg_clustering_coefficient | num_connected_components | modularity | combined_score | actual_combined_rank |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| hepar2 | MMHC | 0.62 | 0.33 | 0.17 | 0.10 | 0.28 | 0.74 | 1 |
| hepar2 | GES | 0.62 | 0.33 | 0.17 | 0.10 | 0.28 | 0.63 | 2 |
| hepar2 | BOSS | 0.62 | 0.33 | 0.17 | 0.10 | 0.28 | 0.41 | 3 |
| win95pts | GES | 0.30 | 0.71 | 0.05 | 0.02 | 0.12 | 0.69 | 1 |
| win95pts | MMHC | 0.30 | 0.71 | 0.05 | 0.02 | 0.12 | 0.61 | 2 |
| win95pts | BOSS | 0.30 | 0.71 | 0.05 | 0.02 | 0.12 | 0.44 | 3 |

Interpretation:

- on `hepar2`, `MMHC` is the best algorithm in this subset
- on `win95pts`, `GES` is the best algorithm in this subset
- these ranks come from benchmark evaluation against ground truth, not from the `pairwise_lite` model itself

#### 2. Mock pairwise examples derived from those ranks

`pairwise_lite` converts the benchmark ranking into pairwise supervision. Conceptually, each training example asks whether the algorithm on the left outperformed the algorithm on the right on the same dataset.

| dataset | left_algorithm | right_algorithm | y | sample_to_feature_ratio | max_abs_correlation | avg_clustering_coefficient | num_connected_components | modularity |
|---|---|---|---:|---:|---:|---:|---:|---:|
| hepar2 | MMHC | GES | 1 | 0.62 | 0.33 | 0.17 | 0.10 | 0.28 |
| hepar2 | GES | MMHC | 0 | 0.62 | 0.33 | 0.17 | 0.10 | 0.28 |
| hepar2 | MMHC | BOSS | 1 | 0.62 | 0.33 | 0.17 | 0.10 | 0.28 |
| hepar2 | BOSS | MMHC | 0 | 0.62 | 0.33 | 0.17 | 0.10 | 0.28 |
| win95pts | GES | MMHC | 1 | 0.30 | 0.71 | 0.05 | 0.02 | 0.12 |
| win95pts | MMHC | GES | 0 | 0.30 | 0.71 | 0.05 | 0.02 | 0.12 |

Here:

- `y = 1` means the left algorithm ranked better than the right algorithm
- `y = 0` means it did not

Internally, the implementation expands these examples into an algorithm-specific signed design matrix, but the table above is the simplest way to understand the supervision signal.

#### 3. Mock learned `pairwise_lite` weights

After fitting logistic regression on many such pairwise examples, the model can be interpreted as one linear scoring function per algorithm over the `pairwise_lite` feature set.

| algorithm | bias | sample_to_feature_ratio | max_abs_correlation | avg_clustering_coefficient | num_connected_components | modularity |
|---|---:|---:|---:|---:|---:|---:|
| MMHC | 0.80 | 0.80 | -0.30 | 0.20 | 0.40 | 0.10 |
| GES | 0.20 | 0.20 | 0.70 | -0.10 | -0.20 | 0.40 |
| BOSS | -0.40 | -0.10 | 0.10 | 0.50 | -0.10 | -0.20 |

Interpretation:

- `MMHC` is favored more on datasets with a higher sample-to-feature ratio
- `GES` benefits more from stronger correlations and higher modularity
- `BOSS` receives more credit from clustering structure in this mock example

#### 4. Mock prediction on a new dataset

Now suppose a new dataset has the following feature values:

| feature | value |
|---|---:|
| sample_to_feature_ratio | 0.55 |
| max_abs_correlation | 0.40 |
| avg_clustering_coefficient | 0.18 |
| num_connected_components | 0.12 |
| modularity | 0.30 |

The model computes one score per algorithm:

```text
score(algorithm) =
  bias
  + w1 * sample_to_feature_ratio
  + w2 * max_abs_correlation
  + w3 * avg_clustering_coefficient
  + w4 * num_connected_components
  + w5 * modularity
```

Using the mock weights above:

| algorithm | score | predicted_rank |
|---|---:|---:|
| MMHC | 1.234 | 1 |
| GES | 0.668 | 2 |
| BOSS | -0.397 | 3 |

So the mock `pairwise_lite` selector would rank the algorithms as:

1. `MMHC`
2. `GES`
3. `BOSS`

This is the key idea:

- benchmark ground truth is used upstream to create `combined_score` and `actual_combined_rank`
- `pairwise_lite` is trained on pairwise preferences derived from those ranks
- at inference time, the trained selector needs only dataset-level features, not the benchmark ground-truth graph

### End-to-end summary

The full training flow is:

1. Run each algorithm on each benchmark dataset with OCT-based hyperparameter tuning.
2. Evaluate the final discovered graph against benchmark ground truth.
3. Turn those evaluation results into `combined_score` and `actual_combined_rank`.
4. Extract dataset-level features from the observed data.
5. Train selector models to recover the benchmark ranking from those dataset-level features alone.

In short:

- benchmark ground truth is used to create labels
- the selector models are trained on those derived labels
- the selector models are later applied using only dataset features, even when no ground truth is available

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
