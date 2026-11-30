import json
from pathlib import Path

results = json.load(open("evals/results/baseline.json", encoding="utf-8"))["rows"]
golden = {g["id"]: g for g in json.load(open("evals/golden_set.json", encoding="utf-8"))}
rows = [r for r in results if "faithful" in r]

agree_f = agree_c = 0
log = []
for r in rows:
    g = golden[r["id"]]
    print("\n" + "=" * 70)
    print(r["id"], "QUESTION:", g["question"])
    print("REFERENCE:", g["reference_answer"])
    print("ANSWER:", r["answer"])
    print(f"JUDGE: faithful={r['faithful']} correct={r['correct']}")
    my_f = input("Your verdict - faithful? (y/n): ").strip().lower() == "y"
    my_c = input("Your verdict - correct? (y/n): ").strip().lower() == "y"
    agree_f += my_f == r["faithful"]
    agree_c += my_c == r["correct"]
    log.append({"id": r["id"], "human_faithful": my_f, "human_correct": my_c})

n = len(rows)
print(f"\nAgreement - faithful: {agree_f}/{n}, correct: {agree_c}/{n}")
Path("evals/results/judge_agreement.json").write_text(json.dumps(log, indent=2), encoding="utf-8")