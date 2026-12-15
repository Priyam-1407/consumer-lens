import sys
from retrieval import Retriever
import generate as g

q = sys.argv[1]
r = Retriever("A3")
_, top = r.search(q, k=1)
print("top score:", round(top, 2), "| threshold:", g.THRESHOLD)
rw = g.rewrite_query(q)
print("rewritten:", rw)
res, _ = r.search(f"{q} {rw}", k=6)
print("retrieved:", sorted({c["section"] for c, _ in res}))
ctx = "\n\n".join(f"[Section {c['section']}] {c['header']}\n{c['text']}" for c, _ in res)
print("RAW LLM OUTPUT:\n", g._call(f"EXCERPTS:\n{ctx}\n\nQUESTION: {q}", g.SYSTEM, json_mode=True))