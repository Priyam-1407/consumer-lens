import json
from retrieval import Retriever

rows = [json.loads(l) for l in open("data/golden.jsonl", encoding="utf-8") if l.strip()]
for name in ["A0", "A1", "A2", "A3"]:
    r = Retriever(name)
    print(f"\n===== {name} =====")
    for row in rows:
        res, top = r.search(row["q"], k=5)
        print(f"{row['id']} gold={row['gold']} top_score={top:.2f} ->",
              [c["id"] for c, _ in res])