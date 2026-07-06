"""
Interface for Gowtham – Evaluation & Benchmarking Module
=========================================================
Project : Quantum Multi-Sentence Coherence Modeling
Author  : Shubhanshu (Technical Lead)

HOW TO USE:
-----------
1. Place this file in the same folder as B_day20_integration_preparation.py
2. In your evaluation scripts, import score_paragraph()
3. Pass each paragraph from ROCStories / DiscoEval as a list of sentences
4. Use the returned dict as input features for your classifier and metrics

Example:
    from interface_for_gowtham import score_paragraph, score_dataset

    result = score_paragraph([
        "Quantum computers use qubits.",
        "Qubits can exist in superposition.",
        "This enables parallel computation."
    ])
    print(result)
    # {
    #   "coherence_score" : 0.1460,
    #   "neighbor_score"  : 0.2879,
    #   "n_shifts"        : 0,
    #   "grade"           : "HIGH",
    #   "label"           : 1
    # }
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts"))
from day20_integration_preparation import CoherencePipeline

# ── Single shared pipeline instance (load model once) ────────────────────────
_pipeline = CoherencePipeline(
    model_name        = "all-mpnet-base-v2",
    similarity_method = "weighted",
    shift_threshold   = 0.55,
)

# ── Thresholds (calibrated from Day 20 experiments) ──────────────────────────
THRESHOLD_HIGH   = 0.12
THRESHOLD_MEDIUM = 0.07


def score_paragraph(sentences: list) -> dict:
    """
    Score a single paragraph for coherence.

    Parameters
    ----------
    sentences : list[str]
        List of sentence strings from one paragraph.
        Minimum 2 sentences required.

    Returns
    -------
    dict with keys:
        coherence_score : float   global coherence (weighted interaction matrix mean)
        neighbor_score  : float   mean adjacent-sentence similarity
        n_shifts        : int     number of detected topic shifts
        grade           : str     "HIGH" | "MEDIUM" | "LOW"
        label           : int     1 = coherent, 0 = incoherent  (for classifier)
    """
    if len(sentences) < 2:
        return {
            "coherence_score" : 0.0,
            "neighbor_score"  : 0.0,
            "n_shifts"        : 0,
            "grade"           : "LOW",
            "label"           : 0,
        }

    result = _pipeline.run(sentences)

    if result.coherence_score >= THRESHOLD_HIGH:
        grade = "HIGH"
        label = 1
    elif result.coherence_score >= THRESHOLD_MEDIUM:
        grade = "MEDIUM"
        label = 1
    else:
        grade = "LOW"
        label = 0

    return {
        "coherence_score" : result.coherence_score,
        "neighbor_score"  : result.neighbor_score,
        "entropy_score"   : result.entropy_score,
        "n_shifts"        : len(result.shift_positions),
        "grade"           : grade,
        "label"           : label,
    }


def score_dataset(paragraphs: list, true_labels: list = None) -> list:
    """
    Score a list of paragraphs (full dataset).

    Parameters
    ----------
    paragraphs   : list[list[str]]   list of paragraphs, each a list of sentences
    true_labels  : list[int]         optional ground-truth labels (1=coherent, 0=incoherent)

    Returns
    -------
    list of dicts, one per paragraph, each containing score_paragraph() output
    plus optional 'true_label' field.
    """
    results = []
    for i, para in enumerate(paragraphs):
        scored = score_paragraph(para)
        scored["paragraph_id"] = i
        if true_labels is not None:
            scored["true_label"] = true_labels[i]
        results.append(scored)
        if (i + 1) % 50 == 0:
            print(f"  Scored {i+1}/{len(paragraphs)} paragraphs…")
    return results


def feature_vector(sentences: list) -> list:
    """
    Returns a flat feature vector for use in sklearn classifiers.

    Feature order: [coherence_score, neighbor_score, n_shifts, entropy_score]

    Example:
        from sklearn.linear_model import LogisticRegression
        X = [feature_vector(para) for para in paragraphs]
        clf = LogisticRegression()
        clf.fit(X, true_labels)
    """
    r = score_paragraph(sentences)
    return [r["coherence_score"], r["neighbor_score"], r["n_shifts"], r["entropy_score"]]


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    COHERENT = [
        "Quantum computers exploit superposition for parallel computation.",
        "Qubits can represent 0 and 1 simultaneously unlike classical bits.",
        "This enables exponential speedup for certain problem classes.",
        "Error correction is the main engineering challenge remaining.",
    ]

    INCOHERENT = [
        "I had pasta for lunch today.",
        "Quantum entanglement links distant particles instantaneously.",
        "The football match ended in a penalty shootout.",
        "Deep learning transformed computer vision research significantly.",
    ]

    print("\n[Coherent Paragraph]")
    print(score_paragraph(COHERENT))

    print("\n[Incoherent Paragraph]")
    print(score_paragraph(INCOHERENT))

    print("\n[Feature Vectors]")
    print("Coherent :", feature_vector(COHERENT))
    print("Incoherent:", feature_vector(INCOHERENT))
