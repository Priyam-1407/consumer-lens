import json
from collections import Counter

def load_golden(path="data/golden.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def check():
    rows = load_golden()
    chunks = json.load(open("data/chunks_A0.json", encoding="utf-8"))
    valid = {c["section"] for c in chunks}
    ids = [r["id"] for r in rows]
    problems = []
    if len(ids) != len(set(ids)):
        problems.append("duplicate ids")
    for r in rows:
        bad = [s for s in r["gold"] if s not in valid]
        if bad:
            problems.append(f"{r['id']}: unknown sections {bad}")
        if r["type"] == "out_of_scope" and r["gold"]:
            problems.append(f"{r['id']}: out_of_scope must have empty gold")
        if r["type"] != "out_of_scope" and not r["gold"]:
            problems.append(f"{r['id']}: non-out_of_scope needs gold")
        if r["split"] not in ("dev", "holdout"):
            problems.append(f"{r['id']}: bad split")
    print("questions:", len(rows))
    print("by type/split:", dict(Counter((r["type"], r["split"]) for r in rows)))
    print("problems:", problems or "none")

if __name__ == "__main__":
    check()