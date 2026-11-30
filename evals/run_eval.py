"""Reproducible evaluation: retrieval metrics (hit@k, recall@k, MRR) and optional answer metrics via an LLM judge.

Usage (from the project root):
    python -m evals.run_eval --corpus evals/corpus --golden evals/golden_set.json --tag baseline --judge

The script builds a fresh index for the chosen chunking settings in a temp folder, so every run is isolated.
Results are written to evals/results/<tag>.json. Compare tags to choose a winning configuration.
"""
import argparse
import asyncio
import json
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from app.config import get_settings
from app.generation import REFUSAL, generate_answer, get_client
from app.guardrails import check_output
from app.ingestion.chunker import chunk_pages
from app.ingestion.extract import SUPPORTED_EXTENSIONS, extract_text
from app.retrieval import retrieve
from app.schemas import ChunkHit
from app.vector_store import VectorStore

JUDGE_PROMPT = """You grade a retrieval-augmented answer. Return ONLY a JSON object: {{"faithful": true|false, "correct": true|false}}
faithful: every claim in ANSWER is supported by SOURCES.
correct: ANSWER agrees with REFERENCE on the key facts.

QUESTION: {question}
REFERENCE: {reference}
SOURCES: {sources}
ANSWER: {answer}"""


def is_relevant(hit: ChunkHit, label: dict) -> bool:
    """A chunk is relevant if it comes from the labelled file and (when given) the labelled page."""
    return hit.file_name == label["file_name"] and (label.get("page") is None or hit.page == label["page"])


def retrieval_metrics(hits: list[ChunkHit], labels: list[dict], k: int) -> tuple[float, float, float]:
    top = hits[:k]
    flags = [any(is_relevant(h, lab) for lab in labels) for h in top]
    hit_at_k = 1.0 if any(flags) else 0.0
    covered = sum(1 for lab in labels if any(is_relevant(h, lab) for h in top))
    recall_at_k = covered / len(labels)
    rr = next((1.0 / (i + 1) for i, f in enumerate(flags) if f), 0.0)
    return hit_at_k, recall_at_k, rr


async def build_index(corpus: Path, chunk_size: int, overlap: int, workdir: Path) -> VectorStore:
    settings = get_settings()
    store = VectorStore(str(workdir / "chroma"), settings.embedding_model)
    for path in sorted(corpus.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        chunks = chunk_pages(extract_text(path), chunk_size, overlap)
        ids = [f"{path.stem}:{c.index}" for c in chunks]
        metas = [
            {"doc_id": path.stem, "file_name": path.name, "page": c.page if c.page is not None else -1, "chunk_index": c.index}
            for c in chunks
        ]
        await store.add_chunks(ids, [c.text for c in chunks], metas)
    return store


async def judge(question: str, reference: str, hits: list[ChunkHit], answer: str) -> dict:
    sources = "\n".join(f"[{i}] {h.text}" for i, h in enumerate(hits, start=1))
    msg = await get_client().chat.completions.create(
        model=get_settings().llm_model,
        max_tokens=60,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, reference=reference, sources=sources, answer=answer)}],
    )
    text = msg.choices[0].message.content
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def avg(values: list[float]) -> float | None:
    values = [float(v) for v in values]
    return round(statistics.mean(values), 4) if values else None


async def main() -> None:
    settings = get_settings()
    p = argparse.ArgumentParser(description="Run the RAG evaluation and save results.")
    p.add_argument("--corpus", required=True, help="Folder with the PDF and DOCX files to index")
    p.add_argument("--golden", default="evals/golden_set.json")
    p.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    p.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    p.add_argument("--k", type=int, default=settings.top_k)
    p.add_argument("--tag", required=True, help="Name for this configuration, e.g. baseline or chunk400")
    p.add_argument("--judge", action="store_true", help="Also generate answers and grade them with the LLM judge")
    args = p.parse_args()

    golden = json.loads(Path(args.golden).read_text())
    workdir = Path(tempfile.mkdtemp(prefix=f"eval-{args.tag}-"))
    try:
        store = await build_index(Path(args.corpus), args.chunk_size, args.chunk_overlap, workdir)
        rows = []
        for item in golden:
            started = time.perf_counter()
            # Threshold -1 returns the full top-k so retrieval metrics are not cut off by the threshold.
            all_hits = await retrieve(store, item["question"], k=args.k, threshold=-1.0)
            row = {"id": item["id"], "type": item["type"]}

            if item["type"] != "unanswerable":
                hit, recall, rr = retrieval_metrics(all_hits, item["relevant"], args.k)
                row.update(hit=hit, recall=recall, rr=rr)

            if args.judge:
                usable = [h for h in all_hits if h.score >= settings.similarity_threshold]
                await asyncio.sleep(5)
                raw = await generate_answer(item["question"], usable)
                answer = check_output(raw, len(usable), [], REFUSAL)
                row["refused"] = answer == REFUSAL
                row["answer"] = answer
                if item["type"] != "unanswerable" and not row["refused"]:
                    await asyncio.sleep(5)
                    verdict = await judge(item["question"], item["reference_answer"], usable, answer)
                    row.update(faithful=bool(verdict["faithful"]), correct=bool(verdict["correct"]))

            row["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            rows.append(row)
            print(f"{item['id']:>6} {item['type']:<13} {json.dumps({k: v for k, v in row.items() if k not in ('answer',)})}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    summary = {
        "n_questions": len(rows),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "hit_at_k": avg([r["hit"] for r in answerable]),
        "recall_at_k": avg([r["recall"] for r in answerable]),
        "mrr": avg([r["rr"] for r in answerable]),
        "latency_ms_median": avg([r["latency_ms"] for r in rows]),
    }
    if args.judge:
        judged = [r for r in answerable if "faithful" in r]
        summary.update(
            faithfulness=avg([r["faithful"] for r in judged]),
            correctness=avg([r["correct"] for r in judged]),
            false_refusal_rate=avg([r["refused"] for r in answerable]),
            unanswerable_refusal_rate=avg([r["refused"] for r in unanswerable]),
        )

    result = {
        "tag": args.tag,
        "config": {
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "k": args.k,
            "similarity_threshold": settings.similarity_threshold,
            "embedding_model": settings.embedding_model,
            "llm_model": settings.llm_model if args.judge else None,
        },
        "summary": summary,
        "rows": rows,
    }
    out = Path("evals/results") / f"{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print("\nSUMMARY", json.dumps(summary, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    asyncio.run(main())
