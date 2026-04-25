from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from selection_training.benchmarking import run_benchmark_suite_with_oct
from selection_training.discovery.base import AlgorithmConfig
from selection_training.discovery.factory import build_algorithm_from_config
from selection_training.pipelines import run_retrieval_training, run_score_calibration
from selection_training.settings import BenchmarkRunConfig, RetrievalTrainingConfig, ScoreCalibrationConfig


class StandaloneTrainingPipelineTests(unittest.TestCase):
    def test_score_calibration_requires_manifest_path(self) -> None:
        with self.assertRaisesRegex(ValueError, "Manifest path is required"):
            run_score_calibration(ScoreCalibrationConfig(manifest_path=None))

    def _write_dataset_and_truth(self, project_root: Path, dataset_name: str) -> None:
        data_dir = project_root / "data"
        truth_dir = project_root / "config" / "ground_truth"
        data_dir.mkdir(parents=True, exist_ok=True)
        truth_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / f"{dataset_name}.csv").write_text("A,B\n0,1\n1,0\n")
        (truth_dir / f"{dataset_name}.json").write_text(
            json.dumps(
                {
                    "dataset_name": dataset_name,
                    "nodes": ["A", "B"],
                    "graph_type": "dag",
                    "directed_edges": [["A", "B"]],
                    "undirected_edges": [],
                    "dag_edges": [["A", "B"]],
                }
            )
        )

    def _write_registry(self, project_root: Path, registry_rows: list[dict[str, object]]) -> Path:
        config_dir = project_root / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        registry_path = config_dir / "benchmark_registry.json"
        registry_path.write_text(json.dumps(registry_rows))
        return registry_path

    def _write_mock_existing_run(
        self,
        project_root: Path,
        *,
        dataset_name: str,
        pre_run_scores: dict[str, float],
        combined_scores: dict[str, float],
    ) -> Path:
        run_dir = project_root / "output" / "existing" / dataset_name / "20260101T000000Z"
        run_dir.mkdir(parents=True, exist_ok=True)

        metadata = {
            "n_samples": 1000.0,
            "n_features": 10.0,
            "sample_to_feature_ratio": 100.0,
            "continuous_ratio": 0.0,
            "categorical_ratio": 1.0,
            "missing_ratio": 0.0,
            "avg_variance": 1.0,
            "avg_skewness": 0.0,
            "avg_kurtosis": 0.0,
            "avg_cardinality": 3.0,
            "max_cardinality": 4.0,
            "cardinality_entropy": 0.5,
            "mean_abs_correlation": 0.2,
            "max_abs_correlation": 0.4,
            "feature_sparsity_ratio": 0.0,
        }
        graph = {
            "graph_density": 0.1,
            "avg_degree": 1.0,
            "degree_gini": 0.2,
            "avg_clustering_coefficient": 0.1,
            "graph_diameter": 2.0,
            "avg_shortest_path_length": 1.5,
            "modularity": 0.2,
            "num_connected_components": 1.0,
            "max_degree_centrality": 0.2,
            "mean_betweenness_centrality": 0.05,
            "max_betweenness_centrality": 0.1,
            "mean_eigenvector_centrality": 0.1,
            "max_eigenvector_centrality": 0.2,
            "num_communities": 2.0,
            "community_size_entropy": 0.4,
        }
        normalized = {**metadata, **graph}

        pd.DataFrame([metadata]).to_csv(run_dir / "metadata_features_table.csv", index=False)
        pd.DataFrame([graph]).to_csv(run_dir / "graph_metrics_table.csv", index=False)
        (run_dir / "normalized_features.json").write_text(json.dumps(normalized))

        rows = []
        for algorithm_name, combined_score in combined_scores.items():
            rows.append(
                {
                    "algorithm_name": algorithm_name,
                    "run_status": "success",
                    "pre_run_score": pre_run_scores[algorithm_name],
                    "shd": float(10.0 - combined_score),
                    "normalized_inverse_shd": combined_score,
                    "adjacency_f1": combined_score,
                    "directed_f1": combined_score / 2.0,
                    "orientation_accuracy_on_recovered_edges": combined_score / 2.0,
                    "structural_score": combined_score,
                    "directed_score": combined_score / 2.0,
                    "combined_score": combined_score,
                    "runtime_seconds": 1.0,
                    "error_message": "",
                }
            )
        pd.DataFrame(rows).to_csv(run_dir / "comparison_table.csv", index=False)
        return project_root / "output" / "existing" / dataset_name

    def test_score_calibration_runs_from_standalone_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            project_root = Path(tmpdir)
            for dataset_name in ("alarm", "child", "survey", "sachs"):
                self._write_dataset_and_truth(project_root, dataset_name)

            registry_rows = [
                {
                    "dataset_name": "alarm",
                    "data_path": "data/alarm.csv",
                    "ground_truth_path": "config/ground_truth/alarm.json",
                    "data_modality": "discrete",
                    "truth_type": "exact_bn_sem",
                    "observational_only": True,
                    "enabled_for_calibration": True,
                    "enabled_for_external_eval": False,
                    "enabled_for_discrete_train": True,
                    "enabled_for_discrete_eval": False,
                },
                {
                    "dataset_name": "child",
                    "data_path": "data/child.csv",
                    "ground_truth_path": "config/ground_truth/child.json",
                    "data_modality": "discrete",
                    "truth_type": "exact_bn_sem",
                    "observational_only": True,
                    "enabled_for_calibration": True,
                    "enabled_for_external_eval": False,
                    "enabled_for_discrete_train": True,
                    "enabled_for_discrete_eval": False,
                },
                {
                    "dataset_name": "survey",
                    "data_path": "data/survey.csv",
                    "ground_truth_path": "config/ground_truth/survey.json",
                    "data_modality": "discrete",
                    "truth_type": "exact_bn_sem",
                    "observational_only": True,
                    "enabled_for_calibration": True,
                    "enabled_for_external_eval": False,
                    "enabled_for_discrete_train": False,
                    "enabled_for_discrete_eval": True,
                },
                {
                    "dataset_name": "sachs",
                    "data_path": "data/sachs.csv",
                    "ground_truth_path": "config/ground_truth/sachs.json",
                    "data_modality": "discrete",
                    "truth_type": "real_reference",
                    "observational_only": True,
                    "enabled_for_calibration": False,
                    "enabled_for_external_eval": True,
                    "enabled_for_discrete_train": False,
                    "enabled_for_discrete_eval": False,
                },
            ]
            registry_path = self._write_registry(project_root, registry_rows)

            manifest = {
                "alarm": str(
                    self._write_mock_existing_run(
                        project_root,
                        dataset_name="alarm",
                        pre_run_scores={"PC_discrete": 0.9, "HC": 0.2},
                        combined_scores={"PC_discrete": 0.8, "HC": 0.3},
                    )
                ),
                "child": str(
                    self._write_mock_existing_run(
                        project_root,
                        dataset_name="child",
                        pre_run_scores={"PC_discrete": 0.3, "HC": 0.8},
                        combined_scores={"PC_discrete": 0.2, "HC": 0.9},
                    )
                ),
                "survey": str(
                    self._write_mock_existing_run(
                        project_root,
                        dataset_name="survey",
                        pre_run_scores={"PC_discrete": 0.6, "HC": 0.4},
                        combined_scores={"PC_discrete": 0.7, "HC": 0.5},
                    )
                ),
                "sachs": str(
                    self._write_mock_existing_run(
                        project_root,
                        dataset_name="sachs",
                        pre_run_scores={"PC_discrete": 0.5, "HC": 0.4},
                        combined_scores={"PC_discrete": 0.6, "HC": 0.7},
                    )
                ),
            }
            manifest_path = project_root / "config" / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))

            result = run_score_calibration(
                ScoreCalibrationConfig(
                    registry_path=str(registry_path),
                    manifest_path=str(manifest_path),
                    output_root=str(project_root / "runs" / "score_calibration"),
                    selected_benchmarks=("alarm", "child", "survey", "sachs"),
                    selected_algorithms=("PC_discrete", "HC"),
                )
            )

            output_dir = Path(result["output_dir"])
            self.assertTrue((output_dir / "learned_score_config.json").exists())
            self.assertTrue((output_dir / "learned_pooled_model.json").exists())
            self.assertTrue((output_dir / "dataset_level_metrics.csv").exists())

            exact_eval_predictions = pd.read_csv(output_dir / "exact_eval_predictions.csv")
            self.assertEqual(set(exact_eval_predictions["dataset_name"]), {"survey"})

    def test_benchmark_runner_writes_oct_tuned_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            project_root = Path(tmpdir)
            data_dir = project_root / "data"
            truth_dir = project_root / "config" / "ground_truth"
            data_dir.mkdir(parents=True, exist_ok=True)
            truth_dir.mkdir(parents=True, exist_ok=True)

            toy_df = pd.DataFrame(
                {
                    "A": [0, 1] * 30,
                    "B": [0, 1, 1, 0] * 15,
                }
            )
            (data_dir / "toy.csv").write_text(toy_df.to_csv(index=False))
            (truth_dir / "toy.json").write_text(
                json.dumps(
                    {
                        "dataset_name": "toy",
                        "nodes": ["A", "B"],
                        "graph_type": "dag",
                        "directed_edges": [["A", "B"]],
                        "undirected_edges": [],
                        "dag_edges": [["A", "B"]],
                    }
                )
            )

            registry_path = self._write_registry(
                project_root,
                [
                    {
                        "dataset_name": "toy",
                        "data_path": "data/toy.csv",
                        "ground_truth_path": "config/ground_truth/toy.json",
                        "data_modality": "discrete",
                        "truth_type": "exact_bn_sem",
                        "observational_only": True,
                        "enabled_for_calibration": True,
                        "enabled_for_external_eval": False,
                        "enabled_for_discrete_train": True,
                        "enabled_for_discrete_eval": False,
                    }
                ],
            )

            config_dir = project_root / "config"
            (config_dir / "algorithms_catalog.json").write_text(
                json.dumps(
                    {
                        "HC": {
                            "adapter": "selection_training.discovery.adapters.score_based:HillClimbingAlgorithm",
                            "hyperparams": {
                                "scoring_method": "bic",
                                "max_indegree": 2,
                                "max_iter": 50,
                                "epsilon": 0.0001,
                            },
                        }
                    }
                )
            )
            (config_dir / "oct_grid.json").write_text(
                json.dumps(
                    {
                        "HC": {
                            "enabled": True,
                            "grid": {
                                "scoring_method": ["bic"],
                                "max_indegree": [2],
                                "max_iter": [50],
                                "epsilon": [0.0001],
                            },
                        }
                    }
                )
            )
            (config_dir / "algorithm_score_profiles.json").write_text(
                json.dumps(
                    {
                        "v3_1_combined": {
                            "HC": {
                                "bias": 0.0,
                                "weights": {
                                    "n_samples": 0.01,
                                    "categorical_ratio": 0.01,
                                    "mean_abs_correlation": 0.01,
                                },
                            }
                        }
                    }
                )
            )

            result = run_benchmark_suite_with_oct(
                BenchmarkRunConfig(
                    registry_path=str(registry_path),
                    output_root=str(project_root / "runs" / "benchmarks"),
                    algorithm_catalog_path=str(config_dir / "algorithms_catalog.json"),
                    oct_grid_path=str(config_dir / "oct_grid.json"),
                    score_profiles_path=str(config_dir / "algorithm_score_profiles.json"),
                    selected_benchmarks=("toy",),
                    selected_algorithms=("HC",),
                    oct_k=3,
                )
            )

            output_dir = Path(result["output_dir"])
            manifest = json.loads((output_dir / "output_manifest.json").read_text())
            self.assertIn("toy", manifest)

            run_dir = Path(manifest["toy"])
            self.assertTrue((run_dir / "comparison_table.csv").exists())
            self.assertTrue((run_dir / "selected_oct_configs.json").exists())
            self.assertTrue((run_dir / "oct_ranked_results.json").exists())
            self.assertTrue((run_dir / "normalized_features.json").exists())

    def test_score_based_adapters_support_ges_and_mmhc(self) -> None:
        rng = np.random.default_rng(42)
        size = 200
        a = rng.integers(0, 2, size=size)
        b = rng.integers(0, 2, size=size)
        c = np.bitwise_xor(a, b)
        d = np.bitwise_or(a, b)
        df = pd.DataFrame({"A": a, "B": b, "C": c, "D": d})
        catalog = {
            "GES": {
                "adapter": "selection_training.discovery.adapters.score_based:GESAlgorithm",
            },
            "MMHC": {
                "adapter": "selection_training.discovery.adapters.score_based:MMHCAlgorithm",
            },
        }

        algorithm_configs = {
            "GES": {"scoring_method": "bic", "min_improvement": 1e-6, "use_cache": True},
            "MMHC": {"scoring_method": "bdeu", "significance_level": 0.05, "tabu_length": 10},
        }

        for algorithm_name, hyperparams in algorithm_configs.items():
            algorithm = build_algorithm_from_config(
                AlgorithmConfig(name=algorithm_name, hyperparams=hyperparams),
                catalog,
            )
            result = algorithm.run(df)
            self.assertEqual(result.algorithm_name, algorithm_name)
            self.assertEqual(result.graph_type, "dag")
            self.assertEqual(result.adj_matrix.shape, (4, 4))
            self.assertEqual(result.nodes, ["A", "B", "C", "D"])
            self.assertIsInstance(result.extra_info.get("score"), float)

    def test_causal_learn_permutation_adapters_support_boss_and_grasp(self) -> None:
        rng = np.random.default_rng(7)
        size = 200
        a = rng.integers(0, 2, size=size)
        b = rng.integers(0, 3, size=size)
        c = (a + b) % 3
        d = (2 * a + c) % 3
        df = pd.DataFrame({"A": a, "B": b, "C": c, "D": d})
        catalog = {
            "BOSS": {
                "adapter": "selection_training.discovery.adapters.causal_learn:BOSSAlgorithm",
            },
            "GRaSP": {
                "adapter": "selection_training.discovery.adapters.causal_learn:GRaSPAlgorithm",
            },
        }

        algorithm_configs = {
            "BOSS": {"score_func": "bdeu", "sample_prior": 1.0, "structure_prior": 1.0},
            "GRaSP": {
                "score_func": "bdeu",
                "sample_prior": 1.0,
                "structure_prior": 1.0,
                "depth": 2,
            },
        }

        for algorithm_name, hyperparams in algorithm_configs.items():
            algorithm = build_algorithm_from_config(
                AlgorithmConfig(name=algorithm_name, hyperparams=hyperparams),
                catalog,
            )
            result = algorithm.run(df)
            self.assertEqual(result.algorithm_name, algorithm_name)
            self.assertEqual(result.graph_type, "cpdag")
            self.assertEqual(result.adj_matrix.shape, (4, 4))
            self.assertEqual(result.nodes, ["A", "B", "C", "D"])
            self.assertEqual(
                result.extra_info.get("score_scale_group"),
                "causal_learn:local_score_BDeu",
            )

    def test_retrieval_training_runs_from_standalone_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            project_root = Path(tmpdir)
            for dataset_name in ("alarm", "child", "survey", "sachs"):
                self._write_dataset_and_truth(project_root, dataset_name)

            registry_rows = [
                {
                    "dataset_name": "alarm",
                    "data_path": "data/alarm.csv",
                    "ground_truth_path": "config/ground_truth/alarm.json",
                    "data_modality": "discrete",
                    "truth_type": "exact_bn_sem",
                    "observational_only": True,
                    "enabled_for_calibration": True,
                    "enabled_for_external_eval": False,
                    "enabled_for_discrete_train": True,
                    "enabled_for_discrete_eval": False,
                },
                {
                    "dataset_name": "child",
                    "data_path": "data/child.csv",
                    "ground_truth_path": "config/ground_truth/child.json",
                    "data_modality": "discrete",
                    "truth_type": "exact_bn_sem",
                    "observational_only": True,
                    "enabled_for_calibration": True,
                    "enabled_for_external_eval": False,
                    "enabled_for_discrete_train": True,
                    "enabled_for_discrete_eval": False,
                },
                {
                    "dataset_name": "survey",
                    "data_path": "data/survey.csv",
                    "ground_truth_path": "config/ground_truth/survey.json",
                    "data_modality": "discrete",
                    "truth_type": "exact_bn_sem",
                    "observational_only": True,
                    "enabled_for_calibration": True,
                    "enabled_for_external_eval": False,
                    "enabled_for_discrete_train": False,
                    "enabled_for_discrete_eval": True,
                },
                {
                    "dataset_name": "sachs",
                    "data_path": "data/sachs.csv",
                    "ground_truth_path": "config/ground_truth/sachs.json",
                    "data_modality": "discrete",
                    "truth_type": "real_reference",
                    "observational_only": True,
                    "enabled_for_calibration": False,
                    "enabled_for_external_eval": True,
                    "enabled_for_discrete_train": False,
                    "enabled_for_discrete_eval": False,
                },
            ]
            registry_path = self._write_registry(project_root, registry_rows)
            algorithms = ("PC_discrete", "FCI", "HC", "Tabu", "K2")

            manifest = {
                "alarm": str(
                    self._write_mock_existing_run(
                        project_root,
                        dataset_name="alarm",
                        pre_run_scores={
                            "PC_discrete": 0.9,
                            "FCI": 0.7,
                            "HC": 0.4,
                            "Tabu": 0.3,
                            "K2": 0.6,
                        },
                        combined_scores={
                            "PC_discrete": 0.95,
                            "FCI": 0.8,
                            "HC": 0.3,
                            "Tabu": 0.2,
                            "K2": 0.7,
                        },
                    )
                ),
                "child": str(
                    self._write_mock_existing_run(
                        project_root,
                        dataset_name="child",
                        pre_run_scores={
                            "PC_discrete": 0.4,
                            "FCI": 0.5,
                            "HC": 0.8,
                            "Tabu": 0.7,
                            "K2": 0.6,
                        },
                        combined_scores={
                            "PC_discrete": 0.2,
                            "FCI": 0.4,
                            "HC": 0.9,
                            "Tabu": 0.8,
                            "K2": 0.7,
                        },
                    )
                ),
                "survey": str(
                    self._write_mock_existing_run(
                        project_root,
                        dataset_name="survey",
                        pre_run_scores={
                            "PC_discrete": 0.6,
                            "FCI": 0.4,
                            "HC": 0.9,
                            "Tabu": 0.7,
                            "K2": 0.5,
                        },
                        combined_scores={
                            "PC_discrete": 0.65,
                            "FCI": 0.3,
                            "HC": 0.95,
                            "Tabu": 0.8,
                            "K2": 0.4,
                        },
                    )
                ),
                "sachs": str(
                    self._write_mock_existing_run(
                        project_root,
                        dataset_name="sachs",
                        pre_run_scores={
                            "PC_discrete": 0.4,
                            "FCI": 0.9,
                            "HC": 0.8,
                            "Tabu": 0.7,
                            "K2": 0.5,
                        },
                        combined_scores={
                            "PC_discrete": 0.5,
                            "FCI": 0.95,
                            "HC": 0.85,
                            "Tabu": 0.8,
                            "K2": 0.4,
                        },
                    )
                ),
            }
            manifest_path = project_root / "config" / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))

            result = run_retrieval_training(
                RetrievalTrainingConfig(
                    registry_path=str(registry_path),
                    manifest_path=str(manifest_path),
                    output_root=str(project_root / "runs" / "retrieval"),
                    selected_benchmarks=("alarm", "child", "survey", "sachs"),
                    selected_algorithms=algorithms,
                )
            )

            output_dir = Path(result["output_dir"])
            self.assertTrue((output_dir / "top3_classifier_model.json").exists())
            self.assertTrue((output_dir / "pairwise_ranking_model.json").exists())
            self.assertTrue((output_dir / "pairwise_lite_model.json").exists())

            dataset_metrics = pd.read_csv(output_dir / "dataset_level_metrics.csv")
            self.assertTrue(
                {
                    "manual",
                    "learned_elastic_net",
                    "top3_classification",
                    "pairwise_linear_ranking",
                    "pairwise_lite_ranking",
                }.issubset(set(dataset_metrics["method"]))
            )


if __name__ == "__main__":
    unittest.main()
