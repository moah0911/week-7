import os
import sys
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset_loader import DatasetLoader, CoherenceExample
from src.cleaning import clean_dataset, generate_validation_report
from src.evaluation import (
    evaluate, format_results_table, save_results,
    evaluate_ranking, evaluate_pairwise_preference,
)
from src.embeddings import get_sentence_transformer, get_bge_m3, encode_sentences
from src.visualization import generate_all_plots
from src.corruption_generator import CorruptionGenerator
from src.reporting import generate_report
from src.baselines.sbert_cosine import score_dataset as cosine_score_dataset
from src.baselines.entity_continuity import score_dataset as entity_score_dataset
from src.baselines.bge_m3_cosine import score_dataset as bge_m3_score_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results"
MAX_EXAMPLES = int(os.environ.get("MAX_EXAMPLES", "2000"))

DATASETS = ["rocstories", "discoeval"]
DISCOEVAL_TASKS = ["DCwiki", "DCchat", "BSOrocstory", "BSOwiki", "BSOarxiv"]
BASELINES = ["cosine", "entity", "bge_m3"]

_sbert_model = None
_bge_m3_model = None


def _get_sbert_model():
    global _sbert_model
    if _sbert_model is None:
        _sbert_model = get_sentence_transformer("all-MiniLM-L6-v2")
    return _sbert_model


def _get_bge_m3_model():
    global _bge_m3_model
    if _bge_m3_model is None:
        _bge_m3_model = get_bge_m3()
    return _bge_m3_model


def _embedding_fn(model):
    def _fn(sentences):
        return encode_sentences(model, sentences, use_cache=True)
    return _fn


def cosine_scoring_fn(sentences_list: List[List[str]]) -> np.ndarray:
    model = _get_sbert_model()
    return cosine_score_dataset(sentences_list, _embedding_fn(model))


def entity_scoring_fn(sentences_list: List[List[str]]) -> np.ndarray:
    def _score():
        return entity_score_dataset(sentences_list)
    return _with_timeout(_score, timeout_seconds=180)


def _with_timeout(fn, timeout_seconds: int = 120):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(fn)
        try:
            return future.result(timeout=timeout_seconds)
        except FutureTimeoutError:
            raise RuntimeError(f"Scoring timed out after {timeout_seconds}s")


def bge_m3_scoring_fn(sentences_list: List[List[str]]) -> np.ndarray:
    model = _get_bge_m3_model()
    if model is None:
        raise RuntimeError("BGE-M3 model failed to load; skipping baseline")

    from src.embeddings import _get_model_name
    model_name = _get_model_name(model)
    if "bge" not in model_name.lower():
        logger.warning(
            f"BGE-M3 model name does not contain 'bge': {model_name}. "
            "This may indicate a cache collision or wrong model loaded."
        )

    def _score():
        return bge_m3_score_dataset(sentences_list, _embedding_fn(model))

    avg_sentences = sum(len(s) for s in sentences_list) / max(len(sentences_list), 1)
    timeout = max(180, int(avg_sentences * 2 * len(sentences_list) / 10))
    return _with_timeout(_score, timeout_seconds=timeout)


_BASELINE_TO_FN = {
    "cosine": cosine_scoring_fn,
    "entity": entity_scoring_fn,
    "bge_m3": bge_m3_scoring_fn,
}


def run_single_experiment(
    dataset_name: str,
    task: Optional[str],
    baseline_name: str,
    scoring_fn,
    test_examples: List[CoherenceExample],
    val_examples: Optional[List[CoherenceExample]] = None,
) -> Dict:
    display_task = task or "default"
    logger.info(
        f"  [{baseline_name}] {dataset_name}/{display_task} "
        f"(test={len(test_examples)}, val={len(val_examples) if val_examples else 0})"
    )

    result = evaluate(
        scoring_fn,
        test_examples,
        val_examples=val_examples,
    )
    result["dataset"] = dataset_name
    result["task"] = display_task
    result["baseline"] = baseline_name

    if "metrics" in result:
        m = result["metrics"]
        ti = result.get("threshold_info", {})
        logger.info(
            f"    acc={m['accuracy']:.4f}  "
            f"f1={m['f1_score']:.4f}  "
            f"k-tau={m['kendall_tau']:.4f}  "
            f"threshold={m['threshold_used']:.2f} "
            f"(method={ti.get('method', 'unknown')})"
        )
    else:
        logger.warning(f"    FAILED: {result.get('error', 'unknown error')}")

    return result


def run_ranking_experiment(
    baseline_name: str,
    scoring_fn,
    test_examples: List[CoherenceExample],
    task: Optional[str],
) -> Optional[Dict]:
    if not test_examples:
        return None
    display_task = task or "default"
    logger.info(f"  [RANKING] {baseline_name} on {display_task}")
    try:
        result = evaluate_ranking(scoring_fn, test_examples, num_variants=5)
        result["baseline"] = baseline_name
        result["task"] = display_task
        logger.info(
            f"    MRR={result['mrr']:.4f}  "
            f"Top1={result['top1_accuracy']:.4f}  "
            f"Spearman={result['spearman_mean']:.4f}  "
            f"NDCG={result['ndcg_mean']:.4f}  "
            f"MeanRank={result['mean_rank']:.1f}"
        )
        return result
    except Exception as e:
        logger.exception(f"Ranking experiment failed for {baseline_name}: {e}")
        return None


def run_pairwise_experiment(
    baseline_name: str,
    scoring_fn,
    test_examples: List[CoherenceExample],
    task: Optional[str],
) -> Optional[Dict]:
    if not test_examples:
        return None
    display_task = task or "default"
    logger.info(f"  [PAIRWISE] {baseline_name} on {display_task}")
    try:
        result = evaluate_pairwise_preference(scoring_fn, test_examples)
        result["baseline"] = baseline_name
        result["task"] = display_task
        logger.info(
            f"    PairAcc={result['pairwise_ranking_accuracy']:.4f}  "
            f"Sep={result['score_separation']:.4f}"
        )
        return result
    except Exception as e:
        logger.exception(f"Pairwise experiment failed for {baseline_name}: {e}")
        return None


def _generate_report(results_json_path: str, output_md_path: str, ranking_results: Dict = None, pairwise_results: Dict = None, corruption_results: Dict = None) -> str:
    return generate_report(
        results_json_path,
        output_md_path,
        ranking_results=ranking_results,
        pairwise_results=pairwise_results,
        corruption_results=corruption_results,
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("COHERENCE BENCHMARK — WEEK 3 EXPERIMENTS")
    logger.info(f"MAX_EXAMPLES={MAX_EXAMPLES}")
    logger.info("=" * 60)

    loader = DatasetLoader(data_dir="data")
    all_results = {}
    summary_results = {}
    ranking_results = {}
    pairwise_results = {}

    for dataset_name in DATASETS:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"DATASET: {dataset_name}")
        logger.info(f"{'=' * 60}")

        tasks = [None] if dataset_name == "rocstories" else DISCOEVAL_TASKS

        for task in tasks:
            display_task = task or "default"

            try:
                test_examples = loader.load(dataset_name, split="test", task=task)
            except Exception as e:
                logger.error(f"  Failed to load test {dataset_name}/{display_task}: {e}")
                continue

            val_examples = None
            try:
                val_examples = loader.load(dataset_name, split="validation", task=task)
                logger.info(f"  Loaded {len(val_examples)} validation examples")
            except Exception as e:
                logger.info(f"  No validation data for {dataset_name}/{display_task}: {e}")

            if not test_examples:
                logger.warning(f"  No test examples for {dataset_name}/{display_task}")
                continue

            cleaned_test, test_cleaning_report = clean_dataset(test_examples)
            test_report = generate_validation_report(cleaned_test, test_cleaning_report)
            logger.info(f"\n{test_report}")

            cleaned_val = None
            if val_examples:
                cleaned_val, _ = clean_dataset(val_examples)

            stats = loader.get_statistics(cleaned_test)
            logger.info(f"  Test statistics: {json.dumps(stats, indent=2)}")

            if len(cleaned_test) > MAX_EXAMPLES:
                logger.info(f"  Limiting test to {MAX_EXAMPLES} examples")
                cleaned_test = cleaned_test[:MAX_EXAMPLES]

            if cleaned_val and len(cleaned_val) > MAX_EXAMPLES:
                logger.info(f"  Limiting validation to {MAX_EXAMPLES} examples")
                cleaned_val = cleaned_val[:MAX_EXAMPLES]

            for baseline_name in BASELINES:
                method_key = f"{baseline_name}_{dataset_name}_{display_task}"

                try:
                    if baseline_name == "cosine":
                        scoring_fn = cosine_scoring_fn
                        display_name = "SBERT Cosine"
                    elif baseline_name == "entity":
                        scoring_fn = entity_scoring_fn
                        display_name = "Entity Continuity"
                    elif baseline_name == "bge_m3":
                        scoring_fn = bge_m3_scoring_fn
                        display_name = "BGE-M3 Cosine"
                    else:
                        continue

                    result = run_single_experiment(
                        dataset_name, task, display_name, scoring_fn,
                        cleaned_test, cleaned_val,
                    )
                    all_results[method_key] = result

                    if "metrics" in result:
                        summary_results[method_key] = {
                            "metrics": {
                                k: v
                                for k, v in result["metrics"].items()
                                if not isinstance(v, (list, np.ndarray))
                            },
                            "threshold_info": result.get("threshold_info", {}),
                        }

                except Exception as e:
                    logger.error(f"  Experiment failed for {method_key}: {e}")
                    all_results[method_key] = {"error": str(e)}

            is_multi_sentence = (task is None) or (task.startswith("DC"))
            if is_multi_sentence:
                for _base_name, _scoring_fn in _BASELINE_TO_FN.items():
                    method_key = f"rank_{_base_name}_{dataset_name}_{display_task}"
                    res = run_ranking_experiment(_base_name, _scoring_fn, cleaned_test, task)
                    if res:
                        ranking_results[method_key] = res

            if task and task.startswith("BSO"):
                for _base_name, _scoring_fn in _BASELINE_TO_FN.items():
                    method_key = f"pair_{_base_name}_{dataset_name}_{display_task}"
                    res = run_pairwise_experiment(_base_name, _scoring_fn, cleaned_test, task)
                    if res:
                        pairwise_results[method_key] = res

            intermediate_save(all_results, summary_results, f"{dataset_name}_{display_task}")

    if summary_results:
        table = format_results_table(summary_results)
        logger.info(f"\n{'=' * 60}")
        logger.info(f"RESULTS SUMMARY\n{table}")
        logger.info(f"{'=' * 60}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(OUTPUT_DIR, f"results_{timestamp}.json")
    save_results(all_results, results_file)

    summary_file = os.path.join(OUTPUT_DIR, f"summary_{timestamp}.json")
    save_results(summary_results, summary_file)

    if ranking_results:
        rank_file = os.path.join(OUTPUT_DIR, f"ranking_{timestamp}.json")
        save_results(ranking_results, rank_file)
        logger.info(f"Ranking results saved to: {rank_file}")

    if pairwise_results:
        pair_file = os.path.join(OUTPUT_DIR, f"pairwise_{timestamp}.json")
        save_results(pairwise_results, pair_file)
        logger.info(f"Pairwise results saved to: {pair_file}")

    logger.info(f"\nFull results saved to: {results_file}")
    logger.info(f"Summary saved to: {summary_file}")

    try:
        generate_all_plots(all_results)
        logger.info("Visualization plots saved to results/figures/")
    except Exception as e:
        logger.warning(f"Visualization failed: {e}")

    try:
        report_path = os.path.join(OUTPUT_DIR, f"report_{timestamp}.md")
        _generate_report(results_file, report_path, ranking_results=ranking_results, pairwise_results=pairwise_results, corruption_results=None)
        logger.info(f"Analysis report saved to: {report_path}")
    except Exception as e:
        logger.warning(f"Report generation failed: {e}")

    logger.info(f"\n{'=' * 60}")
    logger.info("CORRUPTION EXPERIMENTS")
    logger.info(f"{'=' * 60}")
    scoring_fns = [
        ("SBERT Cosine", cosine_scoring_fn),
        ("Entity Continuity", entity_scoring_fn),
        ("BGE-M3 Cosine", bge_m3_scoring_fn),
    ]
    try:
        all_examples = loader.load("rocstories", split="test")
        clean_examples, _ = clean_dataset(all_examples)
        coh = [ex for ex in clean_examples[:MAX_EXAMPLES] if ex.label == 1]
        corruption_summary = run_corruption_experiments(coh, scoring_fns)
        cf = os.path.join(OUTPUT_DIR, f"corruption_summary_{timestamp}.json")
        save_results(corruption_summary, cf)
    except Exception as e:
        logger.warning(f"Corruption experiments failed: {e}")

    logger.info("Experiments complete.")


def intermediate_save(all_results, summary_results, tag):
    if not all_results:
        return
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    f = os.path.join(OUTPUT_DIR, f"results_intermediate_{tag}_{ts}.json")
    s = os.path.join(OUTPUT_DIR, f"summary_intermediate_{tag}_{ts}.json")
    save_results(all_results, f)
    save_results(summary_results, s)
    logger.info(f"Intermediate results saved ({tag})")


def run_corruption_experiments(test_examples, scoring_fns_and_names):
    if not test_examples:
        return {}

    coherent = [ex for ex in test_examples if ex.label == 1]
    if not coherent:
        return {}

    corpus = [ex.sentences for ex in coherent[:200]]
    gen = CorruptionGenerator(source_corpus=corpus, seed=42)
    results = {}

    for ex in coherent[:50]:
        corruptions = gen.generate_all(ex.sentences)
        for corr in corruptions:
            ctype = corr.metadata["corruption_type"]
            for name, scoring_fn in scoring_fns_and_names:
                key = f"{name}_{ctype}"
                try:
                    score = scoring_fn([corr.sentences])[0]
                except Exception as e:
                    score = 0.0
                if key not in results:
                    results[key] = []
                results[key].append(score)

    summary = {}
    for key, scores in results.items():
        summary[key] = {
            "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)),
            "count": len(scores),
        }
    return summary


if __name__ == "__main__":
    main()
