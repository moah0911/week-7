import logging
from typing import List, Callable, Dict, Optional, Any, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from src.dataset_loader import CoherenceExample

logger = logging.getLogger(__name__)


def compute_accuracy(predictions: np.ndarray, labels: np.ndarray) -> float:
    return float(accuracy_score(labels, predictions))


def compute_precision(predictions: np.ndarray, labels: np.ndarray) -> float:
    return float(precision_score(labels, predictions, zero_division=0))


def compute_recall(predictions: np.ndarray, labels: np.ndarray) -> float:
    return float(recall_score(labels, predictions, zero_division=0))


def compute_f1(predictions: np.ndarray, labels: np.ndarray) -> float:
    return float(f1_score(labels, predictions, zero_division=0))


def compute_kendall_tau(scores: np.ndarray, labels: np.ndarray) -> float:
    tau, _ = stats.kendalltau(labels, scores)
    return float(tau) if not np.isnan(tau) else 0.0


def compute_spearman(scores: np.ndarray, labels: np.ndarray) -> float:
    rho, _ = stats.spearmanr(labels, scores)
    return float(rho) if not np.isnan(rho) else 0.0


def compute_roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return 0.0
    try:
        return float(roc_auc_score(labels, scores))
    except Exception:
        return 0.0


def compute_pairwise_ranking_accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    coh_indices = np.where(labels == 1)[0]
    incoh_indices = np.where(labels == 0)[0]

    if len(coh_indices) == 0 or len(incoh_indices) == 0:
        return 0.0

    correct = 0
    total = 0
    for ci in coh_indices:
        for ii in incoh_indices:
            if scores[ci] > scores[ii]:
                correct += 1
            elif scores[ci] == scores[ii]:
                correct += 0.5
            total += 1

    return correct / total if total > 0 else 0.0


def compute_all_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    predictions = (scores >= threshold).astype(int)

    return {
        "accuracy": compute_accuracy(predictions, labels),
        "precision": compute_precision(predictions, labels),
        "recall": compute_recall(predictions, labels),
        "f1_score": compute_f1(predictions, labels),
        "kendall_tau": compute_kendall_tau(scores, labels),
        "spearman": compute_spearman(scores, labels),
        "roc_auc": compute_roc_auc(scores, labels),
        "pairwise_ranking_accuracy": compute_pairwise_ranking_accuracy(scores, labels),
        "threshold_used": threshold,
        "num_examples": len(labels),
        "num_coherent": int(labels.sum()),
        "num_incoherent": int((1 - labels).sum()),
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
    }


def find_optimal_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    metric: str = "f1",
    num_steps: int = 99,
) -> Tuple[float, float, bool]:
    if len(scores) == 0:
        return 0.5, 0.0, False

    s_min, s_max = float(np.min(scores)), float(np.max(scores))
    search_min = max(0.0, s_min - 0.01)
    search_max = min(1.0, s_max + 0.01)

    if search_max <= search_min:
        search_max = search_min + 0.01

    thresholds = np.linspace(search_min, search_max, num=num_steps)
    best_threshold = float(thresholds[len(thresholds) // 2])
    best_value = 0.0

    for threshold in thresholds:
        predictions = (scores >= threshold).astype(int)
        if metric == "f1":
            value = f1_score(labels, predictions, zero_division=0)
        elif metric == "accuracy":
            value = float(np.mean(predictions == labels))
        else:
            raise ValueError(f"Unknown metric: {metric}")

        if value > best_value:
            best_value = value
            best_threshold = float(threshold)

    step = float(thresholds[1] - thresholds[0]) if len(thresholds) > 1 else 0.01
    hit_boundary = np.isclose(best_threshold, search_min, atol=step) or np.isclose(
        best_threshold, search_max, atol=step
    )

    return float(best_threshold), float(best_value), hit_boundary


def evaluate(
    scoring_fn: Callable[[List[List[str]]], np.ndarray],
    examples: List[CoherenceExample],
    val_examples: Optional[List[CoherenceExample]] = None,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    threshold_info = {}

    try:
        sentences_list = [ex.sentences for ex in examples]
        labels = np.array([ex.label for ex in examples])

        logger.info(f"Evaluating on {len(examples)} test examples...")
        scores = scoring_fn(sentences_list)

        if len(scores) != len(labels):
            result["error"] = (
                f"Score count ({len(scores)}) != label count ({len(labels)})"
            )
            return result

        if threshold is not None:
            threshold_info = {"method": "fixed", "value": threshold}
        elif val_examples is not None:
            val_sentences = [ex.sentences for ex in val_examples]
            val_labels = np.array([ex.label for ex in val_examples])

            logger.info(
                f"Optimizing threshold on {len(val_examples)} validation examples..."
            )
            val_scores = scoring_fn(val_sentences)

            opt_threshold, opt_value, hit_boundary = find_optimal_threshold(
                val_scores, val_labels, metric="f1"
            )
            threshold = opt_threshold
            threshold_info = {
                "method": "optimized_on_validation",
                "value": threshold,
                "val_f1_at_threshold": opt_value,
                "hit_boundary": hit_boundary,
                "val_examples": len(val_examples),
            }

            if hit_boundary:
                logger.warning(
                    f"Threshold optimization hit search boundary ({threshold}). "
                    f"True optimum may lie outside [0.01, 0.99]."
                )
        else:
            threshold = 0.5
            threshold_info = {
                "method": "fixed_default",
                "value": 0.5,
                "note": "No validation data provided; using neutral threshold",
            }

        predictions = (scores >= threshold).astype(int)
        metrics = compute_all_metrics(scores, labels, threshold)
        metrics["threshold_info"] = threshold_info

        result["metrics"] = metrics
        result["threshold_info"] = threshold_info

        result["scores"] = scores
        result["labels"] = labels
        result["predictions"] = predictions

        logger.info(
            f"Evaluation complete. "
            f"Accuracy: {metrics['accuracy']:.4f}, "
            f"F1: {metrics['f1_score']:.4f}, "
            f"K-tau: {metrics['kendall_tau']:.4f}, "
            f"Spearman: {metrics['spearman']:.4f}, "
            f"ROC-AUC: {metrics['roc_auc']:.4f}"
        )

    except Exception as e:
        result["error"] = str(e)
        logger.exception(f"Evaluation failed: {e}")

    return result


def format_results_table(results: Dict[str, Dict]) -> str:
    header = (
        f"{'Method':<30} {'Accuracy':>10} {'F1':>10} "
        f"{'K-tau':>10} {'Spearman':>10} {'ROC-AUC':>10} {'PairAcc':>10} {'Threshold':>10}"
    )
    separator = "-" * len(header)

    lines = [separator, header, separator]

    for method_name, result in results.items():
        if "error" in result or "metrics" not in result:
            error_msg = result.get("error", "no metrics")
            lines.append(f"{method_name:<30} ERROR: {error_msg}")
            continue

        m = result["metrics"]
        threshold_str = f"{m.get('threshold_used', 0.5):.2f}"

        lines.append(
            f"{method_name:<30} "
            f"{m['accuracy']:>10.4f} "
            f"{m['f1_score']:>10.4f} "
            f"{m['kendall_tau']:>10.4f} "
            f"{m['spearman']:>10.4f} "
            f"{m['roc_auc']:>10.4f} "
            f"{m['pairwise_ranking_accuracy']:>10.4f} "
            f"{threshold_str:>10}"
        )

    lines.append(separator)
    return "\n".join(lines)


def save_results(results: Dict, filepath: str) -> None:
    import json

    serializable = {}
    for key, value in results.items():
        if isinstance(value, dict):
            serializable[key] = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in value.items()
            }
        elif isinstance(value, np.ndarray):
            serializable[key] = value.tolist()
        else:
            serializable[key] = value

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, default=str)

    logger.info(f"Results saved to {filepath}")


def generate_orderings(paragraph: List[str], num_variants: int = 5) -> List[List[str]]:
    import random
    if len(paragraph) < 2:
        return [list(paragraph)]
    variants = [list(paragraph)]
    seen = {tuple(paragraph)}
    rng = random.Random(42)
    attempts = 0
    while len(variants) <= num_variants and attempts < num_variants * 10:
        shuffled = list(paragraph)
        rng.shuffle(shuffled)
        key = tuple(shuffled)
        if key not in seen:
            seen.add(key)
            variants.append(shuffled)
        attempts += 1
    return variants


def mean_reciprocal_rank(rankings: List[int]) -> float:
    if not rankings:
        return 0.0
    rr = [1.0 / (r + 1) for r in rankings]
    return float(np.mean(rr))


def ndcg_at_k(relevances: np.ndarray, k: int = 5) -> float:
    if len(relevances) == 0:
        return 0.0
    k = min(k, len(relevances))
    gains = 2 ** relevances - 1
    discounts = np.log2(np.arange(2, k + 2))
    dcg = np.sum(gains[:k] / discounts)
    ideal_gains = np.sort(gains)[::-1]
    idcg = np.sum(ideal_gains[:k] / discounts)
    return float(dcg / idcg) if idcg > 0 else 0.0


def evaluate_ranking(
    scoring_fn: Callable[[List[List[str]]], np.ndarray],
    examples: List[CoherenceExample],
    num_variants: int = 5,
    ndcg_k: int = 5,
) -> Dict:
    ranks = []
    top1_correct = 0
    ndcg_scores = []
    spearman_values = []
    per_example = []
    num_ties = 0
    coherent_examples = [ex for ex in examples if ex.label == 1]
    if not coherent_examples:
        return {"error": "no coherent examples"}
    for ex in coherent_examples:
        variants = generate_orderings(ex.sentences, num_variants=num_variants)
        scores = scoring_fn(variants)

        all_identical = len(np.unique(scores)) == 1
        if all_identical:
            num_ties += 1

        order = np.argsort(-scores, kind="mergesort")
        rank_of_original = int(np.where(order == 0)[0][0])
        ranks.append(rank_of_original)
        if rank_of_original == 0:
            top1_correct += 1
        relevances = np.array([1] + [0] * (len(variants) - 1), dtype=float)
        ranked_relevances = relevances[order]
        ndcg_scores.append(ndcg_at_k(ranked_relevances, k=ndcg_k))
        if not all_identical:
            rho, _ = stats.spearmanr(scores, relevances)
        else:
            rho = 0.0
        spearman_values.append(float(rho) if not np.isnan(rho) else 0.0)
        per_example.append({
            "task": ex.task,
            "num_variants": len(variants),
            "predicted_rank_of_original": rank_of_original,
            "all_scores_identical": bool(all_identical),
            "top_score": float(np.max(scores)),
            "original_score": float(scores[0]),
        })
    total = len(coherent_examples)
    return {
        "num_examples": total,
        "num_variants_per_example": num_variants,
        "mrr": mean_reciprocal_rank(ranks),
        "top1_accuracy": top1_correct / total,
        "mean_rank": float(np.mean(ranks)),
        "median_rank": float(np.median(ranks)),
        "ndcg_mean": float(np.mean(ndcg_scores)),
        "spearman_mean": float(np.mean(spearman_values)),
        "num_ties": num_ties,
        "tie_fraction": num_ties / total if total > 0 else 0.0,
        "ranks": ranks,
        "per_example": per_example,
    }


def evaluate_pairwise_preference(
    scoring_fn: Callable[[List[List[str]]], np.ndarray],
    examples: List[CoherenceExample],
) -> Dict:
    correct_scores = []
    reversed_scores = []
    correct_higher = 0
    ties = 0
    for ex in examples:
        if len(ex.sentences) != 2:
            continue
        correct = ex.sentences
        reversed_pair = [ex.sentences[1], ex.sentences[0]]
        scores = scoring_fn([correct, reversed_pair])
        if len(scores) != 2:
            continue
        correct_scores.append(float(scores[0]))
        reversed_scores.append(float(scores[1]))
        if scores[0] > scores[1]:
            correct_higher += 1
        elif scores[0] == scores[1]:
            ties += 1
    total = len(correct_scores)
    if total == 0:
        return {"error": "no valid pairwise examples"}
    return {
        "num_examples": total,
        "pairwise_ranking_accuracy": (correct_higher + 0.5 * ties) / total,
        "correct_mean": float(np.mean(correct_scores)),
        "reversed_mean": float(np.mean(reversed_scores)),
        "score_separation": float(np.mean(correct_scores) - np.mean(reversed_scores)),
        "ties": ties,
    }


EXPECTED_GRAPH_KEYS = {"density", "centrality", "average_edge_weight", "coherence_score"}


def validate_graph_output(output: Dict[str, Any]) -> bool:
    missing = EXPECTED_GRAPH_KEYS - set(output.keys())
    if missing:
        logger.warning(f"Graph output missing keys: {missing}")
        return False
    for key in EXPECTED_GRAPH_KEYS:
        if not isinstance(output[key], (int, float, np.floating, np.integer)):
            logger.warning(f"Graph output key '{key}' is not numeric: {type(output[key])}")
            return False
    return True


def evaluate_graph_scores(
    graph_outputs: List[Dict[str, Any]],
    examples: List[CoherenceExample],
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    if len(graph_outputs) != len(examples):
        return {"error": f"Count mismatch: {len(graph_outputs)} graph outputs vs {len(examples)} examples"}
    valid_outputs = []
    valid_labels = []
    invalid_count = 0
    for out, ex in zip(graph_outputs, examples):
        if validate_graph_output(out):
            valid_outputs.append(out)
            valid_labels.append(ex.label)
        else:
            invalid_count += 1
    if not valid_outputs:
        return {"error": "No valid graph outputs to evaluate"}
    scores = np.array([o["coherence_score"] for o in valid_outputs])
    labels = np.array(valid_labels, dtype=int)
    if threshold is None:
        opt_threshold, _, _ = find_optimal_threshold(scores, labels, metric="f1")
        threshold = opt_threshold
    metrics = compute_all_metrics(scores, labels, threshold)
    metrics["graph_density_mean"] = float(np.mean([o["density"] for o in valid_outputs]))
    metrics["graph_centrality_mean"] = float(np.mean([o["centrality"] for o in valid_outputs]))
    metrics["graph_avg_edge_weight_mean"] = float(np.mean([o["average_edge_weight"] for o in valid_outputs]))
    metrics["invalid_graph_outputs"] = invalid_count
    return {
        "metrics": metrics,
        "scores": scores,
        "labels": labels,
        "threshold_info": {"method": "optimized" if threshold is None else "fixed", "value": threshold},
    }


def compare_graph_to_baseline(
    graph_result: Dict[str, Any],
    baseline_result: Dict[str, Any],
) -> Dict[str, Any]:
    if "error" in graph_result or "error" in baseline_result:
        return {"error": "Cannot compare results with errors"}
    g_scores = graph_result.get("scores")
    b_scores = baseline_result.get("scores")
    labels = graph_result.get("labels")
    if g_scores is None or b_scores is None or labels is None:
        return {"error": "Missing scores or labels in comparison inputs"}
    g_m = graph_result["metrics"]
    b_m = baseline_result["metrics"]
    comparison = {
        "accuracy_delta": g_m["accuracy"] - b_m["accuracy"],
        "f1_delta": g_m["f1_score"] - b_m["f1_score"],
        "roc_auc_delta": g_m["roc_auc"] - b_m["roc_auc"],
        "pairwise_ranking_delta": g_m.get("pairwise_ranking_accuracy", 0.0) - b_m.get("pairwise_ranking_accuracy", 0.0),
    }
    score_diff = g_scores - b_scores
    if len(score_diff) > 1 and np.std(score_diff) > 0:
        t_stat, p_value = stats.ttest_rel(g_scores, b_scores)
        comparison["paired_t_statistic"] = float(t_stat)
        comparison["paired_p_value"] = float(p_value)
        comparison["significant_at_05"] = bool(p_value < 0.05)
    else:
        comparison["paired_t_statistic"] = 0.0
        comparison["paired_p_value"] = 1.0
        comparison["significant_at_05"] = False
    g_auc = g_m["roc_auc"]
    b_auc = b_m["roc_auc"]
    if g_auc > b_auc + 0.005:
        comparison["winner"] = "graph"
    elif b_auc > g_auc + 0.005:
        comparison["winner"] = "baseline"
    else:
        comparison["winner"] = "tie"
    return comparison


def prepare_interaction_matrix(
    sentences: List[str],
    get_embeddings_fn: Callable[[List[str]], np.ndarray],
) -> np.ndarray:
    from src.utils import cosine_similarity
    n = len(sentences)
    if n == 0:
        return np.array([])
    embeddings = get_embeddings_fn(sentences)
    matrix = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if i == j:
                matrix[i, j] = 1.0
            else:
                matrix[i, j] = cosine_similarity(embeddings[i], embeddings[j])
    return matrix


def run_graph_pipeline(
    interaction_matrix: np.ndarray,
    threshold: float = 0.1,
    pipeline_module_path: str = "src.graph_module.pipeline_interface",
) -> Dict[str, Any]:
    try:
        import importlib
        mod = importlib.import_module(pipeline_module_path)
        process_fn = getattr(mod, "process_interaction_matrix")
        result = process_fn(interaction_matrix, threshold)
        if "graph_scores" not in result or "graph_statistics" not in result:
            return {"error": "Graph pipeline returned unexpected structure"}
        return result
    except ImportError as e:
        logger.error(f"Graph module not found at '{pipeline_module_path}': {e}")
        raise
    except Exception as e:
        logger.exception(f"Graph pipeline failed: {e}")
        return {"error": str(e)}
