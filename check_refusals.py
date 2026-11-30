import asyncio
import json
import tempfile
from pathlib import Path

from app.retrieval import retrieve
from evals.run_eval import build_index

IDS = ["q008", "q014", "q021"]
golden = {g["id"]: g for g in json.load(open("evals/golden_set.json", encoding="utf-8"))}


async def main():
    store = await build_index(Path("evals/corpus"), 800, 120, Path(tempfile.mkdtemp()))
    for qid in IDS:
        question = golden[qid]["question"]
        hits = await retrieve(store, question, k=5, threshold=-1.0)
        print(f"\n{qid}: {question}")
        print("  expected file:", golden[qid]["relevant"][0]["file_name"])
        for h in hits:
            print(f"  {h.score:.3f}  {h.file_name}  chunk {h.chunk_index}")


asyncio.run(main())