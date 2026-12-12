"""Retrieval evaluation: hit@5, recall@5, MRR for ablations A0-A3."""
import json, sys, statistics
from collections import defaultdict
from retrieval import Retriever

K = 5

def load(split):
    rows = []
    with open("data/golden.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                r["gold"] = [int(g) for g in r["gold"]]
                if r["split"] == split:
                    rows.append(r)
    return rows

def ranked_sections(results, k=K):
    """chunks -> unique parent sections in rank order."""
    seen, out = set(), []
    for chunk, _ in results:
        s = chunk["section"]
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out[:k]

def score(ranked, gold):
    gold = set(gold)
    hit = 1.0 if gold & set(ranked) else 0.0
    recall = len(gold & set(ranked)) / len(gold)
    rr = next((1 / (i + 1) for i, s in enumerate(ranked) if s in gold), 0.0)
    return hit, recall, rr

def evaluate(retriever, rows):
    answerable = [r for r in rows if r["gold"]]
    by_type, misses = defaultdict(list), []
    for r in answerable:
        results, _ = retriever.search(r["q"], k=10)   # fetch extra, dedupe to 5 sections
        ranked = ranked_sections(results)
        h, rc, rr = score(ranked, r["gold"])
        by_type[r["type"]].append((h, rc, rr))
        by_type["ALL"].append((h, rc, rr))
        if h == 0:
            misses.append((r["id"], r["q"], r["gold"], ranked))
    table = {}
    for t, vals in by_type.items():
        n = len(vals)
        table[t] = {"n": n,
                    "hit@5": round(sum(v[0] for v in vals) / n, 3),
                    "recall@5": round(sum(v[1] for v in vals) / n, 3),
                    "MRR": round(sum(v[2] for v in vals) / n, 3)}
    return table, misses

def refusal_scores(retriever, rows):
    """Top dense score for answerable vs out-of-scope (used to pick a threshold on dev)."""
    ans, oos = [], []
    for r in rows:
        _, top = retriever.search(r["q"], k=5)
        (ans if r["gold"] else oos).append(top)
    return ans, oos

def summary(xs):
    if not xs:
        return "n=0"
    return (f"n={len(xs)} min={min(xs):.2f} "
            f"median={statistics.median(xs):.2f} max={max(xs):.2f}")

if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if split == "holdout" and "--final" not in sys.argv:
        sys.exit("Holdout is for the FINAL run only. Add --final if you really mean it.")
    rows = load(split)
    print(f"split={split} total={len(rows)} answerable={sum(1 for r in rows if r['gold'])}")

    all_results = {}
    for name in ["A0", "A1", "A2", "A3"]:
        ret = Retriever(name)
        table, misses = evaluate(ret, rows)
        all_results[name] = table
        print(f"\n===== {name} =====")
        for t, m in sorted(table.items()):
            print(f"{t:15s} n={m['n']:2d}  hit@5={m['hit@5']:.2f}  "
                  f"recall@5={m['recall@5']:.2f}  MRR={m['MRR']:.2f}")
        if name in ("A1", "A3"):
            print("missed (gold not in top-5):")
            for qid, q, gold, ranked in misses:
                print(f"  {qid} gold={gold} got={ranked} | {q[:60]}")
        if name == "A3":
            ans, oos = refusal_scores(ret, rows)
            print("\nTop dense score, answerable :", summary(ans))
            print("Top dense score, out-of-scope:", summary(oos))

    with open(f"results/retrieval_{split}.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=1)
    print(f"\nsaved results to results/retrieval_{split}.json")
