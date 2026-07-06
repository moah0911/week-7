import pytest
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.literature_comparison import LiteratureComparator, PUBLISHED_BASELINES


class TestLiteratureComparator:
    def setup_method(self):
        self.comparator = LiteratureComparator()

    def test_init_with_default_baselines(self):
        assert len(self.comparator.published) > 0
        assert "DCwiki" in self.comparator.published
        assert "BSOarxiv" in self.comparator.published

    def test_add_published_result(self):
        self.comparator.add_published_result(
            dataset="TestDataset",
            method="Test Method",
            auc=0.85,
            f1=0.83,
            accuracy=0.82,
            citation="Test Citation, 2024",
            year=2024,
        )
        assert "TestDataset" in self.comparator.published
        assert len(self.comparator.published["TestDataset"]["published_results"]) == 1
        assert self.comparator.published["TestDataset"]["published_results"][0]["auc"] == 0.85

    def test_load_our_results_external(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(
                {
                    "results": {
                        "DCwiki": {
                            "classifiers": {
                                "LR": {
                                    "metrics": {"auc": 0.90, "f1": 0.88, "accuracy": 0.87}
                                }
                            }
                        }
                    }
                },
                f,
            )
            f.flush()
            temp_path = f.name

        try:
            results = self.comparator.load_our_results(temp_path)
            assert "DCwiki" in results
            assert "Our LR" in results["DCwiki"]
            assert results["DCwiki"]["Our LR"]["auc"] == 0.90
        finally:
            os.unlink(temp_path)

    def test_load_our_results_internal(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(
                {
                    "systems": [
                        {"config": "LR -- Baseline", "roc_auc": 0.99, "f1_score": 0.98, "accuracy": 0.98}
                    ]
                },
                f,
            )
            f.flush()
            temp_path = f.name

        try:
            results = self.comparator.load_our_results(temp_path)
            assert "internal" in results
            assert "LR -- Baseline" in results["internal"]
        finally:
            os.unlink(temp_path)

    def test_compare_dataset(self):
        our_results = {
            "DCwiki": {
                "Our LR": {"auc": 0.90, "f1": 0.88, "type": "our_method"},
            }
        }
        comparison = self.comparator.compare_dataset("DCwiki", our_results)
        assert "ranking" in comparison
        assert len(comparison["ranking"]) > 0
        assert "delta_auc" in comparison
        assert comparison["our_best_auc"] == 0.90

    def test_compare_dataset_unknown(self):
        comparison = self.comparator.compare_dataset("UnknownDataset", {})
        assert "error" in comparison

    def test_generate_comparison_table(self):
        our_results = {
            "DCwiki": {
                "Our LR": {"auc": 0.90, "f1": 0.88, "type": "our_method"},
            }
        }
        comparison = self.comparator.compare_dataset("DCwiki", our_results)
        table = self.comparator.generate_comparison_table("DCwiki", comparison)
        assert isinstance(table, str)
        assert "DCwiki" in table
        assert "Our LR" in table

    def test_generate_full_report(self):
        our_results = {
            "DCwiki": {
                "Our LR": {"auc": 0.90, "f1": 0.88, "type": "our_method"},
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            report = self.comparator.generate_full_report(our_results, tmpdir)
            assert isinstance(report, str)
            assert "Literature Comparison Report" in report

            assert os.path.exists(os.path.join(tmpdir, "literature_comparison_report.md"))
            assert os.path.exists(os.path.join(tmpdir, "literature_comparison_results.json"))

    def test_ranking_order(self):
        our_results = {
            "DCwiki": {
                "Our LR": {"auc": 0.95, "f1": 0.93, "type": "our_method"},
            }
        }
        comparison = self.comparator.compare_dataset("DCwiki", our_results)
        aucs = [entry["auc"] for entry in comparison["ranking"]]
        assert aucs == sorted(aucs, reverse=True)

    def test_our_method_tagged_correctly(self):
        our_results = {
            "DCwiki": {
                "Our LR": {"auc": 0.90, "f1": 0.88, "type": "our_method"},
            }
        }
        comparison = self.comparator.compare_dataset("DCwiki", our_results)
        our_entries = [e for e in comparison["ranking"] if e["source"] == "our_work"]
        assert len(our_entries) == 1
        assert our_entries[0]["method"] == "Our LR"
