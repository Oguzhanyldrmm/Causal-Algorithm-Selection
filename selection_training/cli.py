from __future__ import annotations

import argparse
from typing import Sequence

from .benchmarking import run_benchmark_suite_with_oct
from .constants import (
    DEFAULT_DISCRETE_ALGORITHMS,
    DEFAULT_PAIRWISE_LITE_FEATURE_NAMES,
    DEFAULT_POOLED_FEATURE_NAMES,
)
from .prediction import run_prediction
from .pipelines import run_retrieval_training, run_score_calibration
from .settings import BenchmarkRunConfig, PredictionConfig, RetrievalTrainingConfig, ScoreCalibrationConfig


def _parse_csv_arg(value: str | None) -> tuple[str, ...] | None:
    if not value:
        return None
    parsed = tuple(item.strip() for item in str(value).split(",") if item.strip())
    return parsed or None


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--registry", default="config/benchmark_registry.json")
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to the output_manifest.json produced by benchmark-run.",
    )
    parser.add_argument("--manual-score-profile", default="v3_1_combined")
    parser.add_argument("--benchmark-track", default="discrete")
    parser.add_argument("--benchmarks", default=None)
    parser.add_argument("--algorithms", default=None)
    parser.add_argument("--allow-incomplete-coverage", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone training pipeline for causal discovery algorithm selection models."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    score_parser = subparsers.add_parser(
        "score-calibration",
        help="Train the elastic-net score calibration model from existing benchmark outputs.",
    )
    _add_common_args(score_parser)
    score_parser.add_argument("--output-root", default="runs/score_calibration")
    score_parser.add_argument(
        "--calibration-mode",
        choices=("per_algorithm", "pooled_common_subset"),
        default="pooled_common_subset",
    )
    score_parser.add_argument("--pooled-features", default=None)
    score_parser.add_argument("--elastic-net-alpha", type=float, default=0.05)
    score_parser.add_argument("--elastic-net-l1-ratio", type=float, default=0.20)
    score_parser.add_argument("--elastic-net-max-iter", type=int, default=20_000)

    retrieval_parser = subparsers.add_parser(
        "retrieval-training",
        help="Train and compare retrieval-oriented selection models from existing benchmark outputs.",
    )
    _add_common_args(retrieval_parser)
    retrieval_parser.add_argument("--output-root", default="runs/retrieval_training")
    retrieval_parser.add_argument("--pooled-features", default=None)
    retrieval_parser.add_argument("--pairwise-lite-features", default=None)
    retrieval_parser.add_argument("--elastic-net-alpha", type=float, default=0.05)
    retrieval_parser.add_argument("--elastic-net-l1-ratio", type=float, default=0.20)
    retrieval_parser.add_argument("--elastic-net-max-iter", type=int, default=20_000)
    retrieval_parser.add_argument("--logistic-c", type=float, default=1.0)
    retrieval_parser.add_argument("--pairwise-lite-c", type=float, default=0.25)
    retrieval_parser.add_argument("--logistic-max-iter", type=int, default=20_000)

    benchmark_parser = subparsers.add_parser(
        "benchmark-run",
        help="Run causal discovery benchmarks with OCT hyperparameter tuning and write training artifacts.",
    )
    benchmark_parser.add_argument("--registry", default="config/benchmark_registry.json")
    benchmark_parser.add_argument("--output-root", default="runs/benchmark_runs")
    benchmark_parser.add_argument("--catalog", default="config/algorithms_catalog.json")
    benchmark_parser.add_argument("--oct-grid", default="config/oct_grid.json")
    benchmark_parser.add_argument("--score-profiles", default="config/algorithm_score_profiles.json")
    benchmark_parser.add_argument("--score-profile", default="v3_1_combined")
    benchmark_parser.add_argument("--benchmarks", default=None)
    benchmark_parser.add_argument("--algorithms", default=None)
    benchmark_parser.add_argument("--max-rows", type=int, default=None)
    benchmark_parser.add_argument("--oct-k", type=int, default=5)
    benchmark_parser.add_argument("--oct-seed", type=int, default=42)
    benchmark_parser.add_argument("--oct-predictor-c", type=float, default=1.0)
    benchmark_parser.add_argument("--oct-predictor-max-iter", type=int, default=200)
    benchmark_parser.add_argument("--oct-parallelism", type=int, default=None)
    benchmark_parser.add_argument("--oct-sparsity-lambda", type=float, default=0.0)

    prediction_parser = subparsers.add_parser(
        "predict-ranking",
        help="Predict a ranked algorithm recommendation for a new dataset using a trained selector artifact.",
    )
    prediction_parser.add_argument("--data", required=True, help="Path to the dataset CSV file.")
    prediction_parser.add_argument("--model", required=True, help="Path to a trained model JSON artifact.")
    prediction_parser.add_argument("--output-root", default="runs/predictions")
    prediction_parser.add_argument("--dataset-name", default=None)
    prediction_parser.add_argument("--algorithms", default=None)
    prediction_parser.add_argument("--manual-score-profile", default="v3_1_combined")
    prediction_parser.add_argument("--score-profiles", default="config/algorithm_score_profiles.json")
    prediction_parser.add_argument("--max-rows", type=int, default=None)
    prediction_parser.add_argument("--top-k", type=int, default=3)
    prediction_parser.add_argument("--correlation-threshold", type=float, default=0.30)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    selected_benchmarks = _parse_csv_arg(getattr(args, "benchmarks", None))
    parsed_algorithms = _parse_csv_arg(getattr(args, "algorithms", None))
    selected_algorithms = parsed_algorithms or DEFAULT_DISCRETE_ALGORITHMS
    require_complete_algorithm_coverage = not bool(getattr(args, "allow_incomplete_coverage", False))

    if args.command == "benchmark-run":
        result = run_benchmark_suite_with_oct(
            BenchmarkRunConfig(
                registry_path=args.registry,
                output_root=args.output_root,
                algorithm_catalog_path=args.catalog,
                oct_grid_path=args.oct_grid,
                score_profiles_path=args.score_profiles,
                score_profile_name=args.score_profile,
                selected_benchmarks=selected_benchmarks,
                selected_algorithms=selected_algorithms,
                max_rows=args.max_rows,
                oct_k=args.oct_k,
                oct_seed=args.oct_seed,
                oct_predictor_c=args.oct_predictor_c,
                oct_predictor_max_iter=args.oct_predictor_max_iter,
                oct_parallelism=args.oct_parallelism,
                oct_sparsity_lambda=args.oct_sparsity_lambda,
            )
        )
        print(result["manifest_path"])
        return

    if args.command == "score-calibration":
        pooled_feature_names = (
            _parse_csv_arg(args.pooled_features) or DEFAULT_POOLED_FEATURE_NAMES
        )
        result = run_score_calibration(
            ScoreCalibrationConfig(
                registry_path=args.registry,
                manifest_path=args.manifest,
                manual_score_profile=args.manual_score_profile,
                benchmark_track=args.benchmark_track,
                selected_benchmarks=selected_benchmarks,
                selected_algorithms=selected_algorithms,
                require_complete_algorithm_coverage=require_complete_algorithm_coverage,
                output_root=args.output_root,
                calibration_mode=args.calibration_mode,
                pooled_feature_names=pooled_feature_names,
                elastic_net_alpha=args.elastic_net_alpha,
                elastic_net_l1_ratio=args.elastic_net_l1_ratio,
                elastic_net_max_iter=args.elastic_net_max_iter,
            )
        )
        print(result["output_dir"])
        return

    if args.command == "predict-ranking":
        result = run_prediction(
            PredictionConfig(
                data_path=args.data,
                model_path=args.model,
                output_root=args.output_root,
                dataset_name=args.dataset_name,
                selected_algorithms=parsed_algorithms,
                manual_score_profile=args.manual_score_profile,
                score_profiles_path=args.score_profiles,
                max_rows=args.max_rows,
                top_k=args.top_k,
                correlation_threshold=args.correlation_threshold,
            )
        )
        print(result["output_dir"])
        return

    pooled_feature_names = _parse_csv_arg(args.pooled_features) or DEFAULT_POOLED_FEATURE_NAMES
    pairwise_lite_feature_names = (
        _parse_csv_arg(args.pairwise_lite_features) or DEFAULT_PAIRWISE_LITE_FEATURE_NAMES
    )
    result = run_retrieval_training(
        RetrievalTrainingConfig(
            registry_path=args.registry,
            manifest_path=args.manifest,
            manual_score_profile=args.manual_score_profile,
            benchmark_track=args.benchmark_track,
            selected_benchmarks=selected_benchmarks,
            selected_algorithms=selected_algorithms,
            require_complete_algorithm_coverage=require_complete_algorithm_coverage,
            output_root=args.output_root,
            pooled_feature_names=pooled_feature_names,
            pairwise_lite_feature_names=pairwise_lite_feature_names,
            elastic_net_alpha=args.elastic_net_alpha,
            elastic_net_l1_ratio=args.elastic_net_l1_ratio,
            elastic_net_max_iter=args.elastic_net_max_iter,
            logistic_c=args.logistic_c,
            pairwise_lite_c=args.pairwise_lite_c,
            logistic_max_iter=args.logistic_max_iter,
        )
    )
    print(result["output_dir"])


if __name__ == "__main__":
    main()
