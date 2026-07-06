import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import tempfile


class TestVisualizationSmoke:
    def setup_method(self):
        self.scores = np.array([0.9, 0.8, 0.3, 0.2, 0.7, 0.4])
        self.labels = np.array([1, 1, 0, 0, 1, 0])
        self.predictions = np.array([1, 1, 0, 0, 1, 0])

    def test_plot_score_distribution(self):
        from src.visualization import plot_score_distribution
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            path = plot_score_distribution(self.scores, self.labels, save_path=f.name)
            assert os.path.exists(path)

    def test_plot_confusion_matrix(self):
        from src.visualization import plot_confusion_matrix
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            path = plot_confusion_matrix(self.labels, self.predictions, save_path=f.name)
            assert os.path.exists(path)

    def test_plot_histogram_analysis(self):
        from src.visualization import plot_histogram_analysis
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            path = plot_histogram_analysis(self.scores, self.labels, save_path=f.name)
            assert os.path.exists(path)

    def test_plot_coherence_score_plot(self):
        from src.visualization import plot_coherence_score_plot
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            path = plot_coherence_score_plot(self.scores, self.labels, save_path=f.name)
            assert os.path.exists(path)

    def test_plot_baseline_comparison(self):
        from src.visualization import plot_baseline_comparison
        results = {
            "cosine_test": {
                "metrics": {"f1_score": 0.8, "roc_auc": 0.85},
            },
            "entity_test": {
                "metrics": {"f1_score": 0.6, "roc_auc": 0.65},
            },
        }
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            path = plot_baseline_comparison(results, metric="f1_score", save_path=f.name)
            assert os.path.exists(path)

    def test_generate_all_plots(self):
        from src.visualization import generate_all_plots
        results = {
            "cosine_test": {
                "metrics": {"f1_score": 0.8, "roc_auc": 0.85},
                "scores": self.scores.tolist(),
                "labels": self.labels.tolist(),
                "predictions": self.predictions.tolist(),
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = generate_all_plots(results, output_dir=tmpdir)
            assert len(paths) > 0
            for p in paths:
                assert os.path.exists(p)
