"""Tests for Day 40 robustness certification."""

import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.corruption_generator import CorruptionGenerator
from src.robustness_certification import (
    CLASSIFIER_FACTORIES,
    CORRUPTION_TIERS,
    FEATURE_GROUP_COLUMNS,
    CertificationResult,
    DegradationPoint,
    RobustnessCertifier,
    StressTestPipeline,
)


PARAGRAPHS: List[List[str]] = [
    [
        "Alice went to the market on Saturday morning.",
        "She bought fresh apples, bread, and cheese.",
        "On her way back she met her neighbor Bob.",
        "They chatted about the new community garden.",
        "Alice returned home feeling pleased with her morning.",
    ],
    [
        "The team finished the project two weeks ahead of schedule.",
        "Their manager praised the engineering effort publicly.",
        "The product launched to strong early reviews.",
        "Customer sign-ups exceeded the first-quarter target.",
        "Leadership announced a small celebration lunch.",
    ],
    [
        "Daniel loves hiking in the mountains every summer.",
        "He always packs a careful map, snacks, and water.",
        "Last weekend he discovered a beautiful hidden lake.",
        "He took many photographs to remember the view.",
        "He plans to return there next year with friends.",
    ],
    [
        "Maya started learning the piano at age seven.",
        "She practices every evening after finishing homework.",
        "Her teacher recently praised her sense of rhythm.",
        "Maya hopes to perform at the school recital.",
        "Her parents bought her a small metronome as a gift.",
    ],
    [
        "The city opened a new public library downtown.",
        "It features a children's reading room on the second floor.",
        "Local authors will host weekly talks there.",
        "Memberships are free for residents in the first year.",
        "Visitors praised the bright, welcoming main hall.",
    ],
]


def _make_features(n: int = 50, seed: int = 7) -> tuple:
    rng = np.random.default_rng(seed)
    feature_cols: List[str] = []
    for grp_cols in FEATURE_GROUP_COLUMNS.values():
        feature_cols.extend(grp_cols)
    feature_cols = list(dict.fromkeys(feature_cols))

    data: dict = {}
    for col in feature_cols:
        if col == "interaction_entropy":
            data[col] = rng.normal(0.0, 1.0, size=n)
        elif col == "topic_velocity":
            data[col] = rng.normal(0.0, 1.0, size=n)
        else:
            data[col] = rng.normal(0.0, 1.0, size=n)

    label_values = np.array([0 if i < n // 2 else 1 for i in range(n)])
    df = pd.DataFrame(data)
    return df, label_values


def _build_paragraph_pool(target: int) -> List[List[str]]:
    pool: List[List[str]] = []
    i = 0
    while len(pool) < target:
        pool.append(PARAGRAPHS[i % len(PARAGRAPHS)])
        i += 1
    return pool


def test_subtle_topic_drift_replaces_n_sentences():
    gen = CorruptionGenerator(source_corpus=PARAGRAPHS, seed=11)
    paragraph = PARAGRAPHS[0]
    out = gen.subtle_topic_drift(paragraph, n_drift_steps=2)
    assert out.metadata["corruption_type"] == "subtle_topic_drift"
    assert out.metadata["n_drift_steps"] == 2
    assert len(out.sentences) == len(paragraph)
    diff_positions = [
        i for i, (a, b) in enumerate(zip(out.sentences, paragraph)) if a != b
    ]
    assert len(diff_positions) == 2


def test_subtle_topic_drift_clamps_intensity():
    gen = CorruptionGenerator(source_corpus=PARAGRAPHS, seed=11)
    paragraph = PARAGRAPHS[0]
    high = gen.subtle_topic_drift(paragraph, n_drift_steps=999)
    assert high.metadata["n_drift_steps"] == len(paragraph)
    low = gen.subtle_topic_drift(paragraph, n_drift_steps=0)
    assert low.metadata["n_drift_steps"] == 1


def test_long_range_disruption_fractional():
    gen = CorruptionGenerator(source_corpus=PARAGRAPHS, seed=12)
    paragraph = PARAGRAPHS[1]
    out = gen.long_range_disruption(paragraph, perturbation_fraction=0.4)
    assert out.metadata["corruption_type"] == "long_range_disruption"
    assert out.metadata["n_perturb"] == 2
    assert len(out.sentences) == len(paragraph)


def test_discourse_disruption_inserts_marker():
    gen = CorruptionGenerator(source_corpus=PARAGRAPHS, seed=13)
    paragraph = PARAGRAPHS[2]
    out = gen.discourse_disruption(paragraph, position=2)
    assert out.metadata["corruption_type"] == "discourse_disruption"
    assert len(out.sentences) == len(paragraph) + 1
    assert out.sentences[2] != paragraph[2]
    assert "Placeholder" not in out.sentences[2]


def test_paraphrase_perturbation_duplicates():
    gen = CorruptionGenerator(source_corpus=PARAGRAPHS, seed=14)
    paragraph = PARAGRAPHS[3]
    out = gen.paraphrase_perturbation(paragraph, n_perturb=2)
    assert out.metadata["corruption_type"] == "paraphrase_perturbation"
    assert len(out.sentences) == len(paragraph) + 2


def test_stress_methods_handle_insufficient_data():
    gen = CorruptionGenerator(source_corpus=PARAGRAPHS, seed=42)
    short_para = ["only one sentence."]
    for method_name in [
        "subtle_topic_drift", "long_range_disruption",
        "paraphrase_perturbation",
    ]:
        method = getattr(gen, method_name)
        kwargs: dict = {}
        if method_name == "subtle_topic_drift":
            kwargs["n_drift_steps"] = 2
        elif method_name == "long_range_disruption":
            kwargs["perturbation_fraction"] = 0.3
        elif method_name == "paraphrase_perturbation":
            kwargs["n_perturb"] = 1
        out = method(short_para, **kwargs)
        assert out.metadata.get("error") == "insufficient_data"

    out_disc = gen.discourse_disruption(["s1.", "s2.", "s3."])
    assert out_disc.metadata["corruption_type"] == "discourse_disruption"
    assert len(out_disc.sentences) == 4


def test_corruption_tiers_structure():
    assert set(CORRUPTION_TIERS.keys()) == {
        "adversarial", "subtle_topic_drift",
        "long_range_disruption", "discourse_disruption",
    }
    for tier, info in CORRUPTION_TIERS.items():
        assert "methods" in info
        assert len(info["methods"]) >= 2
        for method_name, kwargs in info["methods"]:
            assert isinstance(method_name, str)
            assert isinstance(kwargs, dict)


def test_feature_group_columns_known_columns():
    expected_groups = {"baseline", "entropy", "graph_b", "quantum_graph"}
    assert set(FEATURE_GROUP_COLUMNS.keys()) == expected_groups
    for grp, cols in FEATURE_GROUP_COLUMNS.items():
        assert all(isinstance(c, str) and c for c in cols)


def test_classifier_factories_produce_unique_instances():
    rf_a = CLASSIFIER_FACTORIES["RandomForest"]()
    rf_b = CLASSIFIER_FACTORIES["RandomForest"]()
    assert rf_a is not rf_b
    assert rf_a.get_params()["random_state"] == 42


def test_robustness_certifier_rejects_tiny_dataset():
    certifier = RobustnessCertifier(n_folds=5, random_state=42, max_examples=5)
    features = pd.DataFrame({"x": [0.0] * 5})
    labels = pd.Series([0, 1, 0, 1, 0])
    with pytest.raises(ValueError):
        certifier.certify(
            features=features,
            labels=labels,
            paragraphs=PARAGRAPHS,
        )


def test_robustness_certifier_runs_and_returns_tiers():
    features, label_values = _make_features(n=50, seed=7)
    labels = pd.Series(label_values)
    paragraphs = _build_paragraph_pool(50)
    certifier = RobustnessCertifier(n_folds=5, random_state=42, max_examples=50)
    result = certifier.certify(
        features=features,
        labels=labels,
        paragraphs=paragraphs,
        classifier_names=("LogisticRegression",),
        feature_set_names=("baseline", "full"),
    )
    assert isinstance(result, CertificationResult)
    assert "adversarial" in result.tier_results
    assert "subtle_topic_drift" in result.tier_results
    assert "long_range_disruption" in result.tier_results
    assert "discourse_disruption" in result.tier_results

    sample = result.tier_results["adversarial"][0]
    assert isinstance(sample, DegradationPoint)
    assert sample.classifier == "LogisticRegression"
    assert sample.n_samples > 0


def test_degradation_consistent_sign_and_magnitude():
    features, label_values = _make_features(n=50, seed=11)
    labels = pd.Series(label_values)
    paragraphs = _build_paragraph_pool(50)
    certifier = RobustnessCertifier(n_folds=5, random_state=42, max_examples=50)
    result = certifier.certify(
        features=features,
        labels=labels,
        paragraphs=paragraphs,
        classifier_names=("LogisticRegression",),
        feature_set_names=("baseline",),
        tiers=("adversarial",),
    )
    for p in result.tier_results["adversarial"]:
        assert p.degradation == p.baseline_auc - p.corrupted_auc
        assert p.f1_degradation == p.baseline_f1 - p.corrupted_f1
        assert -1.0 <= p.degradation <= 1.0


def test_pipeline_produces_outputs(tmp_path):
    import json as _json
    csv_path = tmp_path / "fused.csv"
    df, label_values = _make_features(n=80, seed=3)
    df.insert(0, "label", label_values)
    df.insert(0, "story_id", [f"id_{i}" for i in range(len(df))])
    df.to_csv(csv_path, index=False)

    data_dir = tmp_path / "data"
    roc_dir = data_dir / "rocstories"
    roc_dir.mkdir(parents=True, exist_ok=True)
    sample_data = [
        {
            "storyid": "id_0",
            "sentence1": "Sentence one of the story.",
            "sentence2": "Sentence two of the story.",
            "sentence3": "Sentence three of the story.",
            "sentence4": "Sentence four of the story.",
            "sentence5": "Sentence five of the story.",
        }
    ] * 10
    with (roc_dir / "test.json").open("w") as f:
        _json.dump(sample_data, f)

    pipeline = StressTestPipeline(
        features_csv=str(csv_path),
        data_dir=str(data_dir),
        results_dir=str(tmp_path / "results"),
        random_state=42,
        max_examples=50,
    )
    result = pipeline.run()

    assert (tmp_path / "results" / "certification_report.md").exists()
    assert (tmp_path / "results" / "robustness_certification_results.json").exists()
    assert (tmp_path / "results" / "degradation_curves.csv").exists()

    payload = _json.loads(
        (tmp_path / "results" / "robustness_certification_results.json").read_text()
    )
    assert "tiers" in payload
    assert set(payload["tiers"].keys()) >= {
        "adversarial", "subtle_topic_drift",
        "long_range_disruption", "discourse_disruption",
    }
    assert "baseline_metrics" in payload


def test_report_includes_baseline_table_and_tier_summaries(tmp_path):
    import json as _json
    csv_path = tmp_path / "fused.csv"
    df, label_values = _make_features(n=80, seed=4)
    df.insert(0, "label", label_values)
    df.insert(0, "story_id", [f"id_{i}" for i in range(len(df))])
    df.to_csv(csv_path, index=False)

    data_dir = tmp_path / "data"
    roc_dir = data_dir / "rocstories"
    roc_dir.mkdir(parents=True, exist_ok=True)
    sample_data = [
        {
            "storyid": "id_0",
            "sentence1": "Sentence one.",
            "sentence2": "Sentence two.",
            "sentence3": "Sentence three.",
            "sentence4": "Sentence four.",
            "sentence5": "Sentence five.",
        }
    ] * 10
    with (roc_dir / "test.json").open("w") as f:
        _json.dump(sample_data, f)

    pipeline = StressTestPipeline(
        features_csv=str(csv_path),
        data_dir=str(data_dir),
        results_dir=str(tmp_path / "results"),
        random_state=42,
        max_examples=50,
    )
    pipeline.run()
    report_text = (tmp_path / "results" / "certification_report.md").read_text()
    assert "## Baseline Metrics" in report_text
    assert "## Tier: adversarial" in report_text
    assert "## Tier: subtle_topic_drift" in report_text
    assert "## Tier: long_range_disruption" in report_text
    assert "## Tier: discourse_disruption" in report_text
    assert "## Caveats and Limitations" in report_text
    assert "Robustness score" in report_text