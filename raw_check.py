import asyncio
import json
import tempfile
from pathlib import Path

from app.generation import generate_answer
from app.retrieval import retrieve
from evals.run_eval import build_index

golden = {g["id"]: g for g in json.load(open("evals/golden_set.json", encoding="utf-8"))}


async def main():
    store = await build_index(Path("evals/corpus"), 800, 120, Path(tempfile.mkdtemp()))
    for qid in ["q008", "q014", "q021"]:
        question = golden[qid]["question"]
        hits = [h for h in await retrieve(store, question, k=5, threshold=-1.0) if h.score >= 0.25]
        raw = await generate_answer(question, hits)
        print(f"\n{qid} RAW MODEL OUTPUT:\n{raw}")


asyncio.run(main())