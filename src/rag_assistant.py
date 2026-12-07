"""
Part D, Task 4: Retrieval-augmented policy assistant.

Run from the TataPlay repository root:
    python src/rag_assistant.py

Reads:
    data/policies/*.txt
    data/raw/policy_eval.csv

Writes:
    outputs/rag_eval.csv

Default embeddings use SentenceTransformerEmbeddingFunction with
all-MiniLM-L6-v2. Set CHROMA_EMBEDDING=onnx to use Chroma's built-in
ONNXMiniLM_L6_V2 embedding function instead.
"""

from __future__ import annotations

import csv
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

import mock_llm
from src.llm_client import call_llm


POLICY_DIR = ROOT / "data" / "policies"
EVAL_FILE = ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_FILE = OUTPUT_DIR / "rag_eval.csv"

DEFAULT_SIZE = 400
DEFAULT_OVERLAP = 60
REJECTION_THRESHOLD = 0.32

# The mock's own stop-word set is deliberately used for the keyword baseline.
STOP_WORDS = mock_llm.STOP


@dataclass
class RetrievedChunk:
    """One retrieved policy passage and its cosine similarity."""

    source: str
    similarity: float
    text: str
    chunk: int


class PolicyRetriever:
    """In-memory Chroma collection supporting chunking, indexing and retrieval."""

    def __init__(self, size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP):
        """Create the embedding function and build a fresh in-memory collection."""
        self.size = size
        self.overlap = overlap
        self.client = chromadb.Client()
        self.embedding_function = self._make_embedding_function()
        collection_name = f"policy_chunks_{size}_{overlap}"
        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass
        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self.embedding_function,
        )
        self.chunks: list[dict[str, Any]] = []
        self._index_policy_files()

    def _make_embedding_function(self):
        """Choose the requested Sentence Transformer or the built-in ONNX model."""
        embedding_mode = os.getenv("CHROMA_EMBEDDING", "sentence-transformers").lower()
        if embedding_mode == "onnx":
            return embedding_functions.ONNXMiniLM_L6_V2()
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

    @staticmethod
    def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
        """Split text into overlapping fixed-character chunks at the required offsets."""
        if size <= 0:
            raise ValueError("size must be positive")
        if overlap < 0 or overlap >= size:
            raise ValueError("overlap must be between 0 and size - 1")
        step = size - overlap
        return [
            text[start : start + size]
            for start in range(0, len(text), step)
            if start + overlap < len(text)
        ]

    def _index_policy_files(self) -> None:
        """Read policy text files, chunk them and add unique IDs plus metadata to Chroma."""
        if not POLICY_DIR.exists():
            raise FileNotFoundError(
                f"Policy directory not found: {POLICY_DIR}. "
                "Run python generate_data.py from the project root first."
            )

        documents: list[str] = []
        ids: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for policy_path in sorted(POLICY_DIR.glob("*.txt")):
            text = policy_path.read_text(encoding="utf-8")
            for chunk_number, chunk in enumerate(
                self.chunk_text(text, self.size, self.overlap)
            ):
                chunk_id = f"{policy_path.name}__chunk_{chunk_number:03d}"
                documents.append(chunk)
                ids.append(chunk_id)
                metadatas.append(
                    {"source": policy_path.name, "chunk": chunk_number}
                )
                self.chunks.append(
                    {
                        "id": chunk_id,
                        "source": policy_path.name,
                        "chunk": chunk_number,
                        "text": chunk,
                    }
                )

        if not documents:
            raise ValueError(f"No policy text chunks found in {POLICY_DIR}")

        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        """Return the top-k policy chunks with cosine similarity (one minus distance)."""
        if k < 1:
            raise ValueError("k must be at least 1")
        result = self.collection.query(
            query_texts=[query],
            n_results=min(k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieved: list[RetrievedChunk] = []
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]

        for document, metadata, distance in zip(documents, metadatas, distances):
            retrieved.append(
                RetrievedChunk(
                    source=metadata["source"],
                    similarity=1.0 - float(distance),
                    text=document,
                    chunk=int(metadata["chunk"]),
                )
            )
        return retrieved


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Public chunking function using the exact required start-position rule."""
    return PolicyRetriever.chunk_text(text, size=size, overlap=overlap)


def retrieve(
    query: str, k: int = 3, retriever: PolicyRetriever | None = None
) -> list[dict[str, Any]]:
    """Retrieve top-k policy chunks as dictionaries containing source, similarity and text."""
    active_retriever = retriever or _get_default_retriever()
    return [
        {
            "source": item.source,
            "similarity": item.similarity,
            "text": item.text,
        }
        for item in active_retriever.retrieve(query, k=k)
    ]


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved passages in the exact filename-delimited context structure."""
    return "\n\n".join(f"[{item.source}]\n{item.text}" for item in chunks)


def answer(
    question: str,
    retriever: PolicyRetriever | None = None,
    threshold: float = REJECTION_THRESHOLD,
) -> tuple[str, list[str]]:
    """Answer from retrieved context only, rejecting questions below the similarity threshold."""
    active_retriever = retriever or _get_default_retriever()
    chunks = active_retriever.retrieve(question, k=3)
    if not chunks or chunks[0].similarity < threshold:
        return "I don't have enough information to answer that.", []

    system_message = (
        "POLICY ASSISTANT. Answer the question using only the context below. "
        "If the context does not contain the answer, say you do not have enough "
        "information; do not use outside knowledge."
    )
    user_message = (
        f"CONTEXT:\n{_format_context(chunks)}\n\nQUESTION:\n{question}"
    )
    response = call_llm(
        [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
        temperature=0.0,
        max_tokens=300,
    )
    return response, list(dict.fromkeys(item.source for item in chunks))


def answer_ungrounded(question: str) -> str:
    """Call the mock with the required ungrounded prompt and no retrieval threshold."""
    response = call_llm(
        [
            {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
            {"role": "user", "content": question},
        ],
        temperature=0.0,
        max_tokens=300,
    )
    return response


def _words(text: str) -> set[str]:
    """Return lowercase alphabetic words, excluding the mock's STOP words."""
    return set(re.findall(r"[a-z]+", text.lower())) - STOP_WORDS


def keyword_baseline(question: str) -> str:
    """Choose the policy with the most shared words; alphabetical order breaks ties."""
    question_words = _words(question)
    policy_scores = []
    for path in sorted(POLICY_DIR.glob("*.txt")):
        policy_words = _words(path.read_text(encoding="utf-8"))
        policy_scores.append((len(question_words & policy_words), path.name))
    # Sorting by negative score then filename makes ties alphabetical.
    return sorted(policy_scores, key=lambda item: (-item[0], item[1]))[0][1]


def _contains_expected_fact(answer_text: str, expected_fact: str) -> bool:
    """Check expected facts case-insensitively while tolerating line-break whitespace."""
    if not expected_fact:
        return False
    normalized_answer = " ".join(answer_text.lower().split())
    normalized_fact = " ".join(expected_fact.lower().split())
    return normalized_fact in normalized_answer


def evaluate_retriever(
    retriever: PolicyRetriever,
    questions: list[dict[str, str]],
    run_model: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate retrieval, grounded answers, ungrounded answers and keyword baseline."""
    rows: list[dict[str, Any]] = []
    answerable_similarities: list[float] = []
    unanswerable_similarities: list[float] = []
    top3_hits = 0
    top1_hits = 0
    baseline_hits = 0
    expected_fact_in_top3 = 0
    grounded_fact_hits = 0
    unanswerable_fallbacks = 0

    for item in questions:
        question = item["question"]
        expected_file = item["expected_file"]
        expected_fact = item["expected_fact"]

        retrieved = retriever.retrieve(question, k=3)
        top1 = retrieved[0]
        top3_sources = [chunk.source for chunk in retrieved]
        is_answerable = bool(expected_file)

        hit_at_3 = bool(is_answerable and expected_file in top3_sources)
        hit_at_1 = bool(is_answerable and top1.source == expected_file)
        if is_answerable:
            top3_hits += int(hit_at_3)
            top1_hits += int(hit_at_1)
            answerable_similarities.append(top1.similarity)
            baseline_hits += int(keyword_baseline(question) == expected_file)
            fact_in_top3 = any(
                _contains_expected_fact(chunk.text, expected_fact)
                for chunk in retrieved
            )
            expected_fact_in_top3 += int(fact_in_top3)
        else:
            unanswerable_similarities.append(top1.similarity)
            fact_in_top3 = False

        if run_model:
            grounded_answer, _sources = answer(
                question, retriever=retriever, threshold=REJECTION_THRESHOLD
            )
            ungrounded = answer_ungrounded(question)
        else:
            grounded_answer = ""
            ungrounded = ""

        grounded_has_fact = _contains_expected_fact(grounded_answer, expected_fact)
        if is_answerable:
            grounded_fact_hits += int(grounded_has_fact)
        elif grounded_answer == "I don't have enough information to answer that.":
            unanswerable_fallbacks += 1

        rows.append(
            {
                "question": question,
                "expected_file": expected_file,
                "top1_source": top1.source,
                "top1_similarity": round(top1.similarity, 6),
                "hit_at_3": hit_at_3,
                "grounded_answer": grounded_answer,
                "ungrounded_answer": ungrounded,
            }
        )

    frame = pd.DataFrame(
        rows,
        columns=[
            "question",
            "expected_file",
            "top1_source",
            "top1_similarity",
            "hit_at_3",
            "grounded_answer",
            "ungrounded_answer",
        ],
    )

    summary = {
        "chunks": len(retriever.chunks),
        "chunk_counts_by_source": {
            source: sum(chunk["source"] == source for chunk in retriever.chunks)
            for source in sorted({chunk["source"] for chunk in retriever.chunks})
        },
        "top3_file_hits": top3_hits,
        "top1_file_hits": top1_hits,
        "answerable_similarity_min": min(answerable_similarities),
        "answerable_similarity_max": max(answerable_similarities),
        "answerable_similarity_mean": sum(answerable_similarities)
        / len(answerable_similarities),
        "unanswerable_similarities": unanswerable_similarities,
        "keyword_baseline_top1_hits": baseline_hits,
        "expected_fact_in_top3": expected_fact_in_top3,
        "grounded_expected_fact_hits": grounded_fact_hits,
        "unanswerable_fallbacks": unanswerable_fallbacks,
    }
    return frame, summary


def load_evaluation_questions() -> list[dict[str, str]]:
    """Load the 16 policy evaluation questions in their original CSV order."""
    if not EVAL_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {EVAL_FILE}. "
            "Run python generate_data.py first."
        )
    with EVAL_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def run_evaluation() -> None:
    """Build both chunk configurations, run the evaluations and write the required CSV."""
    questions = load_evaluation_questions()

    # The reference 400/60 evaluation uses one reset for its grounded run and
    # another reset for the independent ungrounded run.
    retriever_400 = PolicyRetriever(size=400, overlap=60)
    mock_llm.reset()
    results, summary_400 = evaluate_retriever(
        retriever_400, questions, run_model=False
    )

    grounded_answers: list[str] = []
    mock_llm.reset()
    for question_row in questions:
        grounded, _sources = answer(
            question_row["question"],
            retriever=retriever_400,
            threshold=REJECTION_THRESHOLD,
        )
        grounded_answers.append(grounded)

    ungrounded_answers: list[str] = []
    mock_llm.reset()
    for question_row in questions:
        ungrounded_answers.append(answer_ungrounded(question_row["question"]))

    results["grounded_answer"] = grounded_answers
    results["ungrounded_answer"] = ungrounded_answers

    # Calculate grounded answer and fallback checkpoints using the final outputs.
    answerable_rows = [
        (row, answer_text)
        for row, answer_text in zip(questions, grounded_answers)
        if row["expected_file"]
    ]
    unanswerable_rows = [
        answer_text
        for row, answer_text in zip(questions, grounded_answers)
        if not row["expected_file"]
    ]
    grounded_fact_count = sum(
        _contains_expected_fact(answer_text, row["expected_fact"])
        for row, answer_text in answerable_rows
    )
    fallback_count = sum(
        text == "I don't have enough information to answer that."
        for text in unanswerable_rows
    )

    # Chunk-size comparison: rebuild a separate in-memory collection with 200/30.
    small_retriever = PolicyRetriever(size=200, overlap=30)
    mock_llm.reset()
    small_frame, summary_200 = evaluate_retriever(
        small_retriever, questions, run_model=False
    )
    small_fact_count = 0
    small_grounded_fact_count = 0
    mock_llm.reset()
    for row in questions:
        if not row["expected_file"]:
            continue
        top_chunks = small_retriever.retrieve(row["question"], k=3)
        small_fact_count += int(
            any(
                _contains_expected_fact(chunk.text, row["expected_fact"])
                for chunk in top_chunks
            )
        )
        small_answer, _sources = answer(
            row["question"],
            retriever=small_retriever,
            threshold=REJECTION_THRESHOLD,
        )
        small_grounded_fact_count += int(
            _contains_expected_fact(small_answer, row["expected_fact"])
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)

    print("\n400-character chunks / 60 overlap")
    print(f"Total chunks: {summary_400['chunks']}")
    for source, count in summary_400["chunk_counts_by_source"].items():
        print(f"{source}: {count}")
    print(
        f"Correct policy among top 3: {summary_400['top3_file_hits']} / 12"
    )
    print(
        f"Correct policy at top 1: {summary_400['top1_file_hits']} / 12"
    )
    print(
        "Answerable top-1 similarity range: "
        f"{summary_400['answerable_similarity_min']:.3f} to "
        f"{summary_400['answerable_similarity_max']:.3f}; "
        f"mean={summary_400['answerable_similarity_mean']:.3f}"
    )
    print(
        "Unanswerable top-1 similarities: "
        + ", ".join(f"{value:.3f}" for value in summary_400["unanswerable_similarities"])
    )
    print(
        f"Keyword baseline top-1 correct: "
        f"{summary_400['keyword_baseline_top1_hits']} / 12"
    )
    print(f"Grounded answers containing expected fact: {grounded_fact_count} / 12")
    print(f"Unanswerable questions with exact fallback: {fallback_count} / 4")
    print(
        "All ungrounded answers identical: "
        f"{len(set(ungrounded_answers)) == 1}"
    )

    print("\n200-character chunks / 30 overlap")
    print(f"Total chunks: {summary_200['chunks']}")
    print(
        f"Expected facts present in top 3 chunks: {small_fact_count} / 12"
    )
    print(
        f"Grounded answers containing expected fact: "
        f"{small_grounded_fact_count} / 12"
    )
    print(f"\nSaved evaluation: {OUTPUT_FILE.relative_to(ROOT)}")
    print(
        "\nThreshold note: 0.32 is close to the boundary between the "
        "answerable and unanswerable similarity ranges; a narrow margin "
        "means borderline results may change with the embedding build."
    )

    # Identify the closest unanswerable question for the README discussion.
    unanswerable_scored = [
        (row["question"], row["top1_similarity"])
        for row in results.to_dict(orient="records")
        if not row["expected_file"]
    ]
    closest_question, closest_score = max(
        unanswerable_scored, key=lambda item: item[1]
    )
    print(
        "Closest unanswerable question to the rejection threshold: "
        f"{closest_question!r} (similarity={closest_score:.3f})"
    )


# Build the default index only when a caller first invokes retrieve() or answer().
DEFAULT_RETRIEVER: PolicyRetriever | None = None


def _get_default_retriever() -> PolicyRetriever:
    """Create the default 400/60 policy index once, on first use."""
    global DEFAULT_RETRIEVER
    if DEFAULT_RETRIEVER is None:
        DEFAULT_RETRIEVER = PolicyRetriever(size=DEFAULT_SIZE, overlap=DEFAULT_OVERLAP)
    return DEFAULT_RETRIEVER


if __name__ == "__main__":
    run_evaluation()
