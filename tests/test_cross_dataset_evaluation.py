"""
Tests for Cross-Dataset Generalization Evaluation (Day 31)

Tests feature extraction, cross-dataset evaluation, and report generation.
"""

import pytest
import numpy as np
import tempfile
import os

from src.feature_extractor import CoherenceFeatureExtractor, extract_features_from_dataset
from src.cross_dataset_evaluation import CrossDatasetEvaluator, CrossDatasetBenchmark
from src.dataset_loader import CoherenceExample


class TestCoherenceFeatureExtractor:
    """Tests for CoherenceFeatureExtractor class."""

    def test_init_default(self):
        extractor = CoherenceFeatureExtractor()
        assert extractor.model_name == "all-MiniLM-L6-v2"
        assert extractor.batch_size == 32

    def test_init_custom(self):
        extractor = CoherenceFeatureExtractor(model_name="custom-model", batch_size=16)
        assert extractor.model_name == "custom-model"
        assert extractor.batch_size == 16

    def test_get_feature_names(self):
        names = CoherenceFeatureExtractor.get_feature_names()
        assert len(names) == 7
        assert "sbert_cosine" in names
        assert "entity_continuity" in names
        assert "global_coherence" in names
        assert "all_pairs_similarity" in names
        assert "centroid_coherence" in names
        assert "first_last_similarity" in names
        assert "topic_progression" in names

    def test_extract_features_single_too_few_sentences(self):
        extractor = CoherenceFeatureExtractor()
        feat = extractor.extract_features_single(["Only one sentence."])
        assert feat.shape == (7,)
        assert np.all(feat == 0.0)

    def test_extract_features_single_empty(self):
        extractor = CoherenceFeatureExtractor()
        feat = extractor.extract_features_single([])
        assert feat.shape == (7,)
        assert np.all(feat == 0.0)

    def test_extract_features_batch_empty(self):
        extractor = CoherenceFeatureExtractor()
        X = extractor.extract_features_batch([])
        assert X.shape == (0, 7)

    def test_cosine_similarity_identical(self):
        extractor = CoherenceFeatureExtractor()
        vec = np.array([1.0, 0.0, 0.0])
        sim = extractor._cosine_similarity(vec, vec)
        assert abs(sim - 1.0) < 1e-6

    def test_cosine_similarity_orthogonal(self):
        extractor = CoherenceFeatureExtractor()
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 1.0, 0.0])
        sim = extractor._cosine_similarity(a, b)
        assert abs(sim) < 1e-6

    def test_cosine_similarity_zero_vector(self):
        extractor = CoherenceFeatureExtractor()
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([1.0, 0.0, 0.0])
        sim = extractor._cosine_similarity(a, b)
        assert sim == 0.0

    def test_mean_all_pairwise_single(self):
        extractor = CoherenceFeatureExtractor()
        embeddings = np.array([[1.0, 0.0, 0.0]])
        result = extractor._mean_all_pairwise_similarity(embeddings)
        assert result == 0.0

    def test_mean_all_pairwise_identical(self):
        extractor = CoherenceFeatureExtractor()
        embeddings = np.array([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        result = extractor._mean_all_pairwise_similarity(embeddings)
        assert abs(result - 1.0) < 1e-6

    def test_centroid_coherence_single(self):
        extractor = CoherenceFeatureExtractor()
        embeddings = np.array([[1.0, 0.0, 0.0]])
        result = extractor._centroid_coherence(embeddings)
        assert result == 0.0

    def test_centroid_coherence_identical(self):
        extractor = CoherenceFeatureExtractor()
        embeddings = np.array([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        result = extractor._centroid_coherence(embeddings)
        assert abs(result - 1.0) < 1e-6

    def test_first_last_similarity_single(self):
        extractor = CoherenceFeatureExtractor()
        embeddings = np.array([[1.0, 0.0, 0.0]])
        result = extractor._first_last_similarity(embeddings)
        assert result == 0.0

    def test_first_last_similarity_identical(self):
        extractor = CoherenceFeatureExtractor()
        embeddings = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        result = extractor._first_last_similarity(embeddings)
        assert abs(result - 1.0) < 1e-6

    def test_topic_progression_single(self):
        extractor = CoherenceFeatureExtractor()
        embeddings = np.array([[1.0, 0.0, 0.0]])
        result = extractor._topic_progression_smoothness(embeddings)
        assert result == 0.0

    def test_topic_progression_identical(self):
        extractor = CoherenceFeatureExtractor()
        embeddings = np.array([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        result = extractor._topic_progression_smoothness(embeddings)
        assert result > 0.5


class TestCrossDatasetEvaluator:
    """Tests for CrossDatasetEvaluator class."""

    def test_init(self):
        evaluator = CrossDatasetEvaluator()
        assert evaluator.model_name == "all-MiniLM-L6-v2"
        assert evaluator.batch_size == 32
        assert evaluator.random_state == 42

    def test_get_classifier_logistic(self):
        evaluator = CrossDatasetEvaluator()
        clf = evaluator._get_classifier("logistic_regression")
        assert clf.__class__.__name__ == "LogisticRegression"

    def test_get_classifier_random_forest(self):
        evaluator = CrossDatasetEvaluator()
        clf = evaluator._get_classifier("random_forest")
        assert clf.__class__.__name__ == "RandomForestClassifier"

    def test_get_classifier_svm(self):
        evaluator = CrossDatasetEvaluator()
        clf = evaluator._get_classifier("svm")
        assert clf.__class__.__name__ == "SVC"

    def test_get_classifier_unknown(self):
        evaluator = CrossDatasetEvaluator()
        with pytest.raises(ValueError, match="Unknown classifier"):
            evaluator._get_classifier("unknown")

    def test_compute_metrics_basic(self):
        evaluator = CrossDatasetEvaluator()
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        y_scores = np.array([0.2, 0.8, 0.4, 0.3, 0.9])

        metrics = evaluator._compute_metrics(y_true, y_pred, y_scores)

        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1_score" in metrics
        assert "roc_auc" in metrics
        assert metrics["n_samples"] == 5
        assert metrics["n_coherent"] == 3
        assert metrics["n_incoherent"] == 2

    def test_compute_metrics_no_scores(self):
        evaluator = CrossDatasetEvaluator()
        y_true = np.array([0, 1, 1, 0])
        y_pred = np.array([0, 1, 1, 0])

        metrics = evaluator._compute_metrics(y_true, y_pred, None)

        assert metrics["accuracy"] == 1.0
        assert metrics["roc_auc"] == 0.5

    def test_compute_metrics_single_class(self):
        evaluator = CrossDatasetEvaluator()
        y_true = np.array([1, 1, 1, 1])
        y_pred = np.array([1, 1, 1, 1])
        y_scores = np.array([0.9, 0.8, 0.85, 0.95])

        metrics = evaluator._compute_metrics(y_true, y_pred, y_scores)

        assert metrics["accuracy"] == 1.0
        assert metrics["roc_auc"] == 0.5

    def test_train_and_evaluate(self):
        evaluator = CrossDatasetEvaluator()
        np.random.seed(42)
        X_train = np.random.randn(100, 7)
        y_train = (X_train[:, 0] > 0).astype(int)
        X_test = np.random.randn(50, 7)
        y_test = (X_test[:, 0] > 0).astype(int)

        result = evaluator.train_and_evaluate(
            X_train, y_train, X_test, y_test, "logistic_regression"
        )

        assert "train_metrics" in result
        assert "test_metrics" in result
        assert "feature_importance" in result
        assert result["classifier_name"] == "logistic_regression"
        assert result["test_metrics"]["roc_auc"] > 0.5

    def test_extract_feature_importance_logistic(self):
        evaluator = CrossDatasetEvaluator()
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=100)
        X = np.random.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)
        clf.fit(X, y)

        importance = evaluator._extract_feature_importance(clf)

        assert len(importance) == 5
        for i in range(5):
            assert f"feature_{i}" in importance

    def test_compute_generalization_metrics(self):
        evaluator = CrossDatasetEvaluator()
        source_metrics = {"roc_auc": 0.9, "accuracy": 0.85, "f1_score": 0.88}
        target_metrics = {"roc_auc": 0.7, "accuracy": 0.65, "f1_score": 0.68}
        feature_names = ["feat1", "feat2"]
        source_imp = {"feature_0": 0.5, "feature_1": 0.3}
        target_imp = {"feature_0": 0.4, "feature_1": 0.35}

        gm = evaluator._compute_generalization_metrics(
            source_metrics, target_metrics, feature_names, source_imp, target_imp
        )

        assert gm["source_auc"] == 0.9
        assert gm["target_auc"] == 0.7
        assert abs(gm["auc_drop"] - 0.2) < 1e-6
        assert abs(gm["generalization_ratio"] - 0.7 / 0.9) < 1e-6
        assert abs(gm["accuracy_drop"] - 0.2) < 1e-6
        assert abs(gm["f1_drop"] - 0.2) < 1e-6
        assert "feat1" in gm["feature_importance_shift"]
        assert "feat2" in gm["feature_importance_shift"]


class TestCrossDatasetBenchmark:
    """Tests for CrossDatasetBenchmark class."""

    def test_init(self):
        benchmark = CrossDatasetBenchmark()
        assert benchmark.evaluator is not None

    def test_generate_report(self):
        benchmark = CrossDatasetBenchmark()
        results = {
            "rocstories_to_dcwiki": {
                "source": {
                    "dataset": "rocstories",
                    "split": "test",
                    "task": None,
                    "n_examples": 500,
                    "n_coherent": 250,
                    "n_incoherent": 250,
                },
                "target": {
                    "dataset": "discoeval",
                    "split": "test",
                    "task": "DCwiki",
                    "n_examples": 500,
                    "n_coherent": 250,
                    "n_incoherent": 250,
                },
                "source_result": {
                    "test_metrics": {
                        "roc_auc": 0.85,
                        "accuracy": 0.80,
                        "f1_score": 0.82,
                    },
                },
                "target_result": {
                    "test_metrics": {
                        "roc_auc": 0.70,
                        "accuracy": 0.65,
                        "f1_score": 0.68,
                    },
                },
                "generalization_metrics": {
                    "source_auc": 0.85,
                    "target_auc": 0.70,
                    "auc_drop": 0.15,
                    "generalization_ratio": 0.8235,
                    "source_accuracy": 0.80,
                    "target_accuracy": 0.65,
                    "accuracy_drop": 0.15,
                    "source_f1": 0.82,
                    "target_f1": 0.68,
                    "f1_drop": 0.14,
                    "feature_importance_shift": {
                        "sbert_cosine": {
                            "source_importance": 0.5,
                            "target_importance": 0.4,
                            "shift": -0.1,
                            "relative_shift": -0.2,
                        }
                    },
                },
                "feature_names": ["sbert_cosine", "entity_continuity"],
                "classifier": "logistic_regression",
                "elapsed_seconds": 10.5,
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "report.txt")
            report = benchmark.generate_report(results, output_path=output_path)

            assert "CROSS-DATASET GENERALIZATION REPORT" in report
            assert "rocstories_to_dcwiki" in report
            assert "Source AUC" in report
            assert "Target AUC" in report

            assert os.path.exists(output_path)
            with open(output_path, "r") as f:
                saved_report = f.read()
            assert saved_report == report

    def test_generate_report_no_output_path(self):
        benchmark = CrossDatasetBenchmark()
        results = {}
        report = benchmark.generate_report(results)
        assert "CROSS-DATASET GENERALIZATION REPORT" in report


class TestWithRealData:
    """Integration tests with real dataset files."""

    def test_load_rocstories(self):
        evaluator = CrossDatasetEvaluator()
        examples = evaluator.load_dataset("rocstories", split="test", max_examples=10)
        assert len(examples) == 10
        assert all(ex.label in (0, 1) for ex in examples)
        assert all(len(ex.sentences) >= 2 for ex in examples)

    def test_load_discoeval_dcwiki(self):
        evaluator = CrossDatasetEvaluator()
        examples = evaluator.load_dataset("discoeval", split="test", task="DCwiki", max_examples=10)
        assert len(examples) == 10
        assert all(ex.label in (0, 1) for ex in examples)

    def test_load_discoeval_dcchat(self):
        evaluator = CrossDatasetEvaluator()
        examples = evaluator.load_dataset("discoeval", split="test", task="DCchat", max_examples=10)
        assert len(examples) == 10
        assert all(ex.label in (0, 1) for ex in examples)

    def test_load_discoeval_bso(self):
        evaluator = CrossDatasetEvaluator()
        examples = evaluator.load_dataset("discoeval", split="test", task="BSOrocstory", max_examples=10)
        assert len(examples) == 10
        assert all(ex.label in (0, 1) for ex in examples)
