# Evaluation

> TEMPLATE. Every number below must come from `evals/results/*.json` produced by your own runs. Do not submit numbers you did not measure.

## Golden set

- **Size:** TBD (minimum 25).
- **Composition:** TBD: answerable, reworded, multi-part, and unanswerable (minimum 5). Count each type.
- **Labels:** Each answerable question lists the (file, page) pairs that contain its answer, plus a reference answer.
- **How it was written:** TBD: who wrote it, from which passages, and whether any question was checked by a second person.

## Frameworks and why

- **Retrieval metrics:** hit@k, recall@k and MRR, computed by `evals/run_eval.py`. Standard, easy to reproduce, and they show which stage fails.
- **Answer metrics:** LLM-as-a-judge for faithfulness and correctness. RAGAS is an option; a custom judge was used here so the prompt and output are visible and easy to explain. TBD: state whether you also tried RAGAS.
- **Tracing:** TBD (Langfuse or logs), if used.

## Judge reliability

- A sample of TBD items was graded by hand. Agreement with the judge: TBD %.
- Disagreements and what they show: TBD.

## Results

| Config | chunk size / overlap | k | hit@k | recall@k | MRR | faithfulness | correctness | unanswerable refused | false refusal |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 800 / 120 | 5 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| chunk400 | 400 / 60 | 5 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

Reproduce with:

```bash
python -m evals.run_eval --corpus evals/corpus --tag baseline --judge
python -m evals.run_eval --corpus evals/corpus --tag chunk400 --chunk-size 400 --chunk-overlap 60 --judge
```

## Winner

TBD: which configuration won, on which metrics, and by how much. Note any metric where the winner was worse.

## Failure analysis

For each failed question, record the type, what was retrieved, and the cause. Examples of causes to check: the right chunk was not retrieved (retrieval), the chunk was retrieved but the model answered wrongly (generation), the answer was split across two chunks (chunking), or the model answered an unanswerable question (guardrail).

- TBD
- Human check: I graded the 21 answered questions myself. For correctness, I compared each answer with the reference answer. For faithfulness, I opened the cited chunk in the source document and checked that every claim in the answer appeared in it.

Agreement with the judge: faithfulness 21/21 (100%), correctness 21/21 (100%).

Disagreements: none.

Limitations: the sample is small (21 answers), and the judge and the generator are both Gemini models, so they may share the same blind spots. Agreement shows the judge matches my reading on these answers, not that it would catch every error.