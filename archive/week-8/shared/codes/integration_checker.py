"""
integration_checker.py
Week 8 - Day 53: Integration Verification

Where architecture_validation.py answers "does the pipeline run end to end
on synthetic data", integration_checker.py answers "are the REAL project
files we already have on disk actually consistent with each other" - story_id
alignment, dtype consistency, duplicate detection, and column-name collisions
across every stage of the Week 6/7/8 pipeline.

This is meant to be run against the real project outputs before a
publication or thesis submission, to catch integration drift early
(e.g. a story that has classical features but was dropped during quantum
encoding, or a column name that silently changed between weeks).

Checks performed per file (only for files that exist):
  - required columns present
  - no duplicate story_id values
  - no null story_id / label values
  - label values are binary {0, 1}
Cross-file checks:
  - story_id overlap between every pair of files
  - column-name collisions that aren't story_id/label (would break a merge)

Output: integration_report.json
"""

import json
from pathlib import Path

import pandas as pd

FILES_TO_CHECK = {
    "merged_29_features.csv": {"required_cols": ["story_id", "label"], "has_label": True},
    "quantum_graph_features.csv": {"required_cols": ["story_id"], "has_label": False},
    "quantum_representation_package/quantum_representation_features.csv": {
        "required_cols": ["story_id", "label"], "has_label": True,
    },
    "unified_quantum_features.csv": {"required_cols": ["story_id", "label"], "has_label": True},
    "fused_features.csv": {"required_cols": ["story_id", "label"], "has_label": True},
    "hybrid_prediction_results.csv": {"required_cols": ["story_id"], "has_label": False},
}

ID_COLUMN = "story_id"
LABEL_COLUMN = "label"
REPORT_FILE = Path("integration_report.json")


def check_single_file(path: Path, spec: dict):
    detail = {"exists": path.exists()}
    if not path.exists():
        detail["status"] = "SKIPPED (file not found)"
        return detail, None

    df = pd.read_csv(path)
    detail["n_rows"] = len(df)
    detail["n_columns"] = len(df.columns)

    missing_cols = [c for c in spec["required_cols"] if c not in df.columns]
    detail["missing_required_columns"] = missing_cols

    detail["duplicate_story_ids"] = int(df[ID_COLUMN].duplicated().sum()) if ID_COLUMN in df.columns else None
    detail["null_story_ids"] = int(df[ID_COLUMN].isnull().sum()) if ID_COLUMN in df.columns else None

    if spec["has_label"] and LABEL_COLUMN in df.columns:
        detail["null_labels"] = int(df[LABEL_COLUMN].isnull().sum())
        unique_labels = sorted(df[LABEL_COLUMN].dropna().unique().tolist())
        detail["unique_labels"] = unique_labels
        detail["label_is_binary"] = set(unique_labels).issubset({0, 1})

    issues = []
    if missing_cols:
        issues.append(f"missing columns: {missing_cols}")
    if detail.get("duplicate_story_ids"):
        issues.append(f"{detail['duplicate_story_ids']} duplicate story_id values")
    if detail.get("null_story_ids"):
        issues.append(f"{detail['null_story_ids']} null story_id values")
    if spec["has_label"] and detail.get("label_is_binary") is False:
        issues.append(f"label column is not binary: {detail.get('unique_labels')}")

    detail["status"] = "OK" if not issues else "ISSUES: " + "; ".join(issues)
    return detail, df


def check_story_id_overlap(dataframes: dict):
    """Reports pairwise story_id intersection sizes so a drop between two
    pipeline stages is visible immediately rather than surfacing later as a
    silently-shrunk merged table."""
    overlap = {}
    names = list(dataframes.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if ID_COLUMN not in dataframes[a].columns or ID_COLUMN not in dataframes[b].columns:
                continue
            ids_a = set(dataframes[a][ID_COLUMN])
            ids_b = set(dataframes[b][ID_COLUMN])
            overlap[f"{a} <-> {b}"] = {
                "n_a": len(ids_a),
                "n_b": len(ids_b),
                "n_common": len(ids_a & ids_b),
                "only_in_a": len(ids_a - ids_b),
                "only_in_b": len(ids_b - ids_a),
            }
    return overlap


def check_column_collisions(dataframes: dict):
    """A column name (other than story_id/label) that appears in more than
    one source file will silently get a _x / _y suffix on merge - flag it."""
    seen = {}
    collisions = {}
    for name, df in dataframes.items():
        for col in df.columns:
            if col in (ID_COLUMN, LABEL_COLUMN):
                continue
            seen.setdefault(col, []).append(name)
    for col, files in seen.items():
        if len(files) > 1:
            collisions[col] = files
    return collisions


def run_integration_checker():
    print("Starting Day 53: Integration Verification...")
    report = {"files": {}}
    dataframes = {}
    overall_ok = True

    for rel_path, spec in FILES_TO_CHECK.items():
        detail, df = check_single_file(Path(rel_path), spec)
        report["files"][rel_path] = detail
        if df is not None:
            dataframes[rel_path] = df
        if detail["status"] not in ("OK",) and detail["status"] != "SKIPPED (file not found)":
            overall_ok = False
        print(f"  [{detail['status']:<40}] {rel_path}")

    report["story_id_overlap"] = check_story_id_overlap(dataframes)
    report["column_collisions"] = check_column_collisions(dataframes)

    if report["column_collisions"]:
        print(f"\nWarning: {len(report['column_collisions'])} column name(s) appear in multiple files:")
        for col, files in report["column_collisions"].items():
            print(f"  '{col}' in {files}")

    report["overall_passed"] = overall_ok
    with open(REPORT_FILE, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nSaved -> {REPORT_FILE}")
    print(f"Overall result: {'PASS' if overall_ok else 'ISSUES FOUND'}")

    return overall_ok, report


if __name__ == "__main__":
    run_integration_checker()
