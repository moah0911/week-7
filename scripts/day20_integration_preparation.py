"""
Day 20 – Integration Preparation
==================================
Project : Quantum Multi-Sentence Coherence Modeling
Author  : Nanduri Sai Bhaskar (Week 3)

Objective:
    Consolidate all Week 3 components into reusable, clean interfaces
    ready for downstream graph-based coherence modules.

    Deliverables:
        - CoherencePipeline   : end-to-end preprocessing → embedding → matrix
        - GraphExporter       : exports interaction matrices as adjacency lists
                                (compatible with NetworkX / graph construction)
        - CoherenceReport     : human-readable summary of a paragraph's coherence

    The graph module (Week 4) will consume:
        - adjacency list  (edge list with weights)
        - node features   (sentence embeddings)
        - coherence scores

Usage:
    python day20_integration_preparation.py
"""

import numpy as np
import json
import csv
import os
import re
import unicodedata
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# 0.  LIGHTWEIGHT PREPROCESSOR
#     (self-contained version; no spaCy dependency for portability)
# ──────────────────────────────────────────────────────────────────────────────

def preprocess(text: str) -> List[str]:
    """
    Lightweight preprocessing: clean text and split into sentences.
    Does not require spaCy — uses regex-based sentence splitting for
    portability in the integration layer.
    """
    # Normalize unicode
    text = unicodedata.normalize("NFKC", text)
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    # Remove HTML-like tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Add space after sentence-ending punctuation if missing
    text = re.sub(r"([.!?])([A-Z])", r"\1 \2", text)
    # Split into sentences
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 5]


# ──────────────────────────────────────────────────────────────────────────────
# 1.  DATA CLASSES  (graph-module compatible schema)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SentenceNode:
    """A single sentence represented as a graph node."""
    node_id       : int
    sentence      : str
    embedding     : List[float]
    position      : int   # original position in paragraph

    def to_dict(self):
        return {
            "node_id"   : self.node_id,
            "sentence"  : self.sentence,
            "position"  : self.position,
            "embedding" : self.embedding,   # full vector for graph module
        }


@dataclass
class EdgeRecord:
    """A directed/undirected edge between two sentence nodes."""
    source         : int
    target         : int
    weight         : float
    method         : str    # 'cosine' | 'weighted' | etc.
    is_neighbor    : bool   # True if |source - target| == 1


@dataclass
class CoherenceResult:
    """Full coherence analysis result for one paragraph."""
    paragraph_id      : str
    sentences         : List[str]
    coherence_score   : float
    neighbor_score    : float
    shift_positions   : List[Tuple[int, int, float]]  # (i, j, sim) for topic shifts
    nodes             : List[SentenceNode] = field(default_factory=list)
    edges             : List[EdgeRecord]   = field(default_factory=list)
    matrix_normalized : Optional[List[List[float]]] = None
    entropy_score     : float = 0.0


# ──────────────────────────────────────────────────────────────────────────────
# 2.  COHERENCE PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

class CoherencePipeline:
    """
    End-to-end pipeline:
        raw text → preprocess → embed → interaction matrix → coherence result

    Parameters
    ----------
    model_name        : SentenceTransformer model to use
    similarity_method : 'cosine' | 'weighted'
    distance_decay    : decay factor for weighted method
    shift_threshold   : minimum neighbor sim below which a shift is flagged
    """

    def __init__(
        self,
        model_name        : str   = "all-mpnet-base-v2",
        similarity_method : str   = "cosine",
        distance_decay    : float = 0.5,
        shift_threshold   : float = 0.55,
    ):
        self.model_name        = model_name
        self.similarity_method = similarity_method
        self.distance_decay    = distance_decay
        self.shift_threshold   = shift_threshold

        print(f"  Loading {model_name}…")
        self._model = SentenceTransformer(model_name)
        print(f"  ✓ {model_name} ready")

    # ------------------------------------------------------------------
    def _embed(self, sentences: List[str]) -> np.ndarray:
        return self._model.encode(sentences, normalize_embeddings=True,
                                  show_progress_bar=False)

    # ------------------------------------------------------------------
    def _build_matrix(self, emb: np.ndarray) -> np.ndarray:
        cos = cosine_similarity(emb)
        if self.similarity_method == "weighted":
            N   = len(emb)
            pos = np.array([[np.exp(-self.distance_decay * abs(i - j))
                             for j in range(N)] for i in range(N)], dtype=np.float32)
            mat = (cos * pos).astype(np.float32)
        else:
            mat = cos.astype(np.float32)
        return mat

    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(mat: np.ndarray) -> np.ndarray:
        mn, mx = mat.min(), mat.max()
        if mx - mn < 1e-10:
            return np.zeros_like(mat)
        return ((mat - mn) / (mx - mn)).astype(np.float32)

    # ------------------------------------------------------------------
    def _coherence_score(self, mat_norm: np.ndarray) -> float:
        N = len(mat_norm)
        vals = [mat_norm[i, j] for i in range(N) for j in range(N) if i != j]
        return float(np.mean(vals)) if vals else 0.0

    def _neighbor_score(self, mat_norm: np.ndarray) -> float:
        N = len(mat_norm)
        if N < 2:
            return 0.0
        return float(np.mean([mat_norm[i, i+1] for i in range(N-1)]))

    def _detect_shifts(self, mat: np.ndarray, sentences: List[str]):
        shifts = []
        for i in range(len(sentences) - 1):
            s = float(mat[i, i+1])
            if s < self.shift_threshold:
                shifts.append((i, i+1, round(s, 4)))
        return shifts

    # ------------------------------------------------------------------
    def run(self, text_or_sentences, paragraph_id: str = "para_0") -> CoherenceResult:
        """
        Run the full pipeline on a paragraph.

        Parameters
        ----------
        text_or_sentences : str or List[str]
            Raw paragraph text (will be preprocessed) or pre-split sentences.
        paragraph_id : str
            Identifier for this paragraph (used in exports).
        """
        # Step 1: preprocess
        if isinstance(text_or_sentences, str):
            sentences = preprocess(text_or_sentences)
        else:
            sentences = [s.strip() for s in text_or_sentences if len(s.strip()) > 5]

        if len(sentences) < 2:
            raise ValueError("Need at least 2 sentences for coherence analysis.")

        # Step 2: embed
        emb = self._embed(sentences)

        # Step 3: interaction matrix
        mat      = self._build_matrix(emb)
        mat_norm = self._normalize(mat)

        # Step 4: metrics
        c_score  = self._coherence_score(mat_norm)
        n_score  = self._neighbor_score(mat_norm)
        shifts   = self._detect_shifts(mat, sentences)

        # Step 5: build graph-compatible nodes and edges
        nodes = [
            SentenceNode(
                node_id   = i,
                sentence  = s,
                embedding = emb[i].tolist(),
                position  = i,
            )
            for i, s in enumerate(sentences)
        ]

        edges = []
        N = len(sentences)
        for i in range(N):
            for j in range(i + 1, N):
                w = float(mat_norm[i, j])
                if w > 0.01:   # prune very weak edges for graph efficiency
                    edges.append(EdgeRecord(
                        source      = i,
                        target      = j,
                        weight      = round(w, 4),
                        method      = self.similarity_method,
                        is_neighbor = (j == i + 1),
                    ))

        entropy = 0.0

        return CoherenceResult(
            paragraph_id      = paragraph_id,
            sentences         = sentences,
            coherence_score   = round(c_score, 4),
            neighbor_score    = round(n_score, 4),
            shift_positions   = shifts,
            nodes             = nodes,
            edges             = edges,
            matrix_normalized = mat_norm.tolist(),
            entropy_score = round(float(entropy), 4),
        )


# ──────────────────────────────────────────────────────────────────────────────
# 3.  GRAPH EXPORTER
# ──────────────────────────────────────────────────────────────────────────────

class GraphExporter:
    """
    Exports a CoherenceResult to graph-module–compatible formats:
        - JSON  (full structured data)
        - CSV edge list  (source, target, weight — ready for NetworkX)
        - CSV node features  (node_id, position, embedding vector)
    """

    @staticmethod
    def to_json(result: CoherenceResult, path: str):
        data = {
            "paragraph_id"    : result.paragraph_id,
            "n_sentences"     : len(result.sentences),
            "coherence_score" : result.coherence_score,
            "neighbor_score"  : result.neighbor_score,
            "shift_positions" : result.shift_positions,
            "sentences"       : result.sentences,
            "nodes"           : [n.to_dict() for n in result.nodes],
            "edges"           : [
                {"source": e.source, "target": e.target,
                 "weight": e.weight, "method": e.method, "is_neighbor": e.is_neighbor}
                for e in result.edges
            ],
            "matrix_normalized": result.matrix_normalized,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"  [Exported JSON]   → {path}")

    @staticmethod
    def to_edge_list_csv(result: CoherenceResult, path: str, threshold: float = 0.3):
        """
        Export weighted edge list.  Only includes edges above threshold.
        Format: source_id, target_id, weight, is_neighbor
        """
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source", "target", "weight", "is_neighbor"])
            for e in result.edges:
                if e.weight >= threshold:
                    writer.writerow([e.source, e.target, e.weight, int(e.is_neighbor)])
        print(f"  [Exported Edges]  → {path}  "
              f"({sum(1 for e in result.edges if e.weight >= threshold)} edges, threshold={threshold})")

    @staticmethod
    def to_node_features_csv(result: CoherenceResult, path: str):
        """
        Export node features (without full embedding to keep CSV readable).
        For full embeddings use to_json().
        """
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["node_id", "position", "sentence_preview"])
            for n in result.nodes:
                writer.writerow([n.node_id, n.position, n.sentence[:60]])
        print(f"  [Exported Nodes]  → {path}  ({len(result.nodes)} nodes)")


# ──────────────────────────────────────────────────────────────────────────────
# 4.  COHERENCE REPORT GENERATOR
# ──────────────────────────────────────────────────────────────────────────────

class CoherenceReport:
    """
    Generates a human-readable coherence report for a CoherenceResult.
    """

    THRESHOLDS = {
        "coherence_score" : {"high": 0.12, "medium": 0.07},
        "neighbor_score"  : {"high": 0.25, "medium": 0.15},
    }

    @staticmethod
    def _grade(score: float, metric: str) -> str:
        t = CoherenceReport.THRESHOLDS.get(metric, {"high": 0.7, "medium": 0.5})
        if score >= t["high"]  : return "HIGH   ✓"
        if score >= t["medium"]: return "MEDIUM ≈"
        return "LOW    ✗"

    @classmethod
    def print_report(cls, result: CoherenceResult):
        sep = "─" * 60
        print(f"\n{sep}")
        print(f"  COHERENCE REPORT  —  {result.paragraph_id}")
        print(sep)
        print(f"  Sentences         : {len(result.sentences)}")
        print(f"  Coherence Score   : {result.coherence_score:.4f}  "
              f"[{cls._grade(result.coherence_score, 'coherence_score')}]")
        print(f"  Neighbor Score    : {result.neighbor_score:.4f}  "
              f"[{cls._grade(result.neighbor_score, 'neighbor_score')}]")
        print(f"  Topic Shifts (≤threshold): {len(result.shift_positions)}")
        if result.shift_positions:
            for (i, j, s) in result.shift_positions:
                print(f"    → S{i+1} → S{j+1}  sim={s:.4f}  "
                      f'"{result.sentences[i][:38]}…" → "{result.sentences[j][:38]}…"')
        print(f"  Graph Nodes       : {len(result.nodes)}")
        print(f"  Graph Edges       : {len(result.edges)}")
        print(sep)


# ──────────────────────────────────────────────────────────────────────────────
# 5.  DEMO RUN
# ──────────────────────────────────────────────────────────────────────────────

print("=" * 65)
print("  DAY 20 – INTEGRATION PREPARATION")
print("=" * 65)

pipeline  = CoherencePipeline(model_name="all-mpnet-base-v2",
                               similarity_method="weighted",
                               shift_threshold=0.55)
exporter  = GraphExporter()
reporter  = CoherenceReport()

TEST_PARAGRAPHS = {
    "coherent_quantum": [
        "Quantum computing exploits quantum mechanical phenomena for computation.",
        "Superposition allows qubits to encode multiple states simultaneously.",
        "Quantum entanglement correlates qubits regardless of physical separation.",
        "Quantum interference amplifies the probability of correct computation paths.",
        "These combined effects give quantum computers an exponential advantage.",
        "Hardware implementations include superconducting qubits and trapped ions.",
        "Error correction remains the primary engineering challenge today.",
    ],
    "topic_shift_para": [
        "Natural language processing enables computers to understand text.",
        "Transformers replaced recurrent networks as the dominant architecture.",
        "Pre-training on large corpora yields powerful general representations.",
        "I went to the market and bought some fresh vegetables.",   # shift
        "Fine-tuning adapts pre-trained models to specific NLP tasks.",
        "BERT, GPT, and T5 are widely used transformer-based language models.",
    ],
    "incoherent_para": [
        "My favourite colour is dark blue.",
        "Quantum entanglement was proposed by Einstein, Podolsky, and Rosen.",
        "The train arrived twenty minutes late due to signal failure.",
        "Deep learning has transformed computer vision significantly.",
        "I prefer tea over coffee in the mornings.",
    ],
}

os.makedirs("day20_exports", exist_ok=True)
results = {}

for pid, sentences in TEST_PARAGRAPHS.items():
    result = pipeline.run(sentences, paragraph_id=pid)
    results[pid] = result
    reporter.print_report(result)
    exporter.to_json(result,             f"day20_exports/{pid}.json")
    exporter.to_edge_list_csv(result,    f"day20_exports/{pid}_edges.csv",    threshold=0.1)
    exporter.to_node_features_csv(result, f"day20_exports/{pid}_nodes.csv")


# ──────────────────────────────────────────────────────────────────────────────
# 6.  VISUALIZATION OF EXPORTED MATRICES
# ──────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Day 20 – Integration Preparation\n"
             "Normalized Interaction Matrices (graph-ready)", fontsize=12, fontweight="bold")

cmaps = ["Blues", "Greens", "Oranges"]
for ax, (pid, result), cmap in zip(axes, results.items(), cmaps):
    mat  = np.array(result.matrix_normalized)
    labs = [f"S{i+1}" for i in range(len(result.sentences))]
    sns.heatmap(mat, ax=ax, cmap=cmap, annot=True, fmt=".2f",
                xticklabels=labs, yticklabels=labs,
                vmin=0, vmax=1, linewidths=0.4, linecolor="white",
                annot_kws={"size": 7})
    ax.set_title(f"{pid}\n"
                 f"coh={result.coherence_score:.3f}  nbr={result.neighbor_score:.3f}",
                 fontsize=9)
    ax.tick_params(labelsize=7)

plt.tight_layout()
plt.savefig("day20_integration_matrices.png", dpi=150, bbox_inches="tight")
print("\n  [Plot saved] → day20_integration_matrices.png")
plt.show()

# ──────────────────────────────────────────────────────────────────────────────
# 7.  GRAPH FORMAT VERIFICATION
# ──────────────────────────────────────────────────────────────────────────────

print("\n" + "─" * 65)
print("  GRAPH FORMAT VERIFICATION")
print("─" * 65)
print("  Verifying that exported JSON is NetworkX-loadable format…\n")

for pid in TEST_PARAGRAPHS:
    jpath = f"day20_exports/{pid}.json"
    with open(jpath) as f:
        data = json.load(f)
    n_nodes = len(data["nodes"])
    n_edges = len(data["edges"])
    embed_dim = len(data["nodes"][0]["embedding"]) if n_nodes > 0 else 0
    print(f"  {pid}:")
    print(f"    Nodes: {n_nodes}   Edges: {n_edges}   Embedding dim: {embed_dim}")
    print(f"    Coherence: {data['coherence_score']}   "
          f"Neighbor: {data['neighbor_score']}   "
          f"Shifts: {len(data['shift_positions'])}")

print("\n  Schema validated.  Graph module can now:")
print("    G = nx.Graph()")
print("    for node in data['nodes']:")
print("        G.add_node(node['node_id'], embedding=node['embedding'], sentence=node['sentence'])")
print("    for edge in data['edges']:")
print("        G.add_edge(edge['source'], edge['target'], weight=edge['weight'])")

print("\n  [Day 20 complete]\n")
