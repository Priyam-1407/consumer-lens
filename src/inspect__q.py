import sys
from retrieval import Retriever
from evaluate import load, ranked_sections

cfg = sys.argv[1] if len(sys.argv) > 1 else "A3"
qtype = sys.argv[2] if len(sys.argv) > 2 else "vocab_mismatch"
ret = Retriever(cfg)
for r in load("dev"):
    if r["type"] == qtype:
        res, _ = ret.search(r["q"], k=10)
        print(r["id"], "gold", r["gold"], "got", ranked_sections(res), "|", r["q"][:50])