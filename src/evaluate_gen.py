"""Generation evaluation: refusal correctness, citation accuracy, faithfulness (LLM judge)."""
import json, sys, time
from retrieval import Retriever
from evaluate import load
from generate import answer, _call

JUDGE_SYSTEM = """You are a strict fact-checker. You get EXCERPTS from a law and an ANSWER written from them.
List every claim in the ANSWER that is NOT supported by the EXCERPTS, including claims that stretch or reclassify what the excerpts say.
Return JSON: {"unsupported": [short strings], "supported": true if the list is empty else false}"""

PAUSE = 6   # seconds between questions (free-tier rate limits); lower if no 429s

def judge(out):
    raw = _call(f"EXCERPTS:\n{out['context']}\n\nANSWER:\n{out['answer']}", JUDGE_SYSTEM, json_mode=True)
    try:
        j = json.loads(raw)
        return bool(j.get("supported")), j.get("unsupported", [])
    except Exception:
        return None, ["judge parse error"]

def pct(a, b):
    return f"{a}/{b} = {a / b:.2f}" if b else "n/a (n=0)"

def main(split):
    rows = load(split)
    ret = Retriever("A3")
    results = []
    for r in rows:
        try:
            out = answer(r["q"], ret)
            rec = {"id": r["id"], "type": r["type"], "q": r["q"], "gold": r["gold"],
                   "refused": out["refused"], "citations": out["citations"],
                   "answer": out["answer"], "missing": out.get("missing", "")}
            if not out["refused"]:
                rec["faithful"], rec["unsupported"] = judge(out)
        except Exception as e:
            rec = {"id": r["id"], "error": str(e)}
        results.append(rec)
        print(rec["id"], "ERROR " + rec["error"] if "error" in rec else
              f"refused={rec['refused']} cites={rec['citations']} faithful={rec.get('faithful')}")
        time.sleep(PAUSE)

    done = [x for x in results if "error" not in x]
    oos = [x for x in done if not x["gold"]]
    ans = [x for x in done if x["gold"] and x["type"] != "partial"]
    par = [x for x in done if x["type"] == "partial"]
    print(f"\nsplit={split}  questions={len(rows)}  errors={len(results) - len(done)}")
    print("Refusal correct on out-of-scope :", pct(sum(x["refused"] for x in oos), len(oos)))
    print("Answered (not over-refused)     :", pct(sum(not x["refused"] for x in ans), len(ans)))
    print("Partial (answered / refused)    :", sum(not x["refused"] for x in par), "/",
          sum(x["refused"] for x in par), "of", len(par))
    cited = [x for x in ans if not x["refused"]]
    if cited:
        prec = sum(len(set(x["citations"]) & set(x["gold"])) / len(x["citations"]) for x in cited) / len(cited)
        cov = sum(len(set(x["citations"]) & set(x["gold"])) / len(x["gold"]) for x in cited) / len(cited)
        print(f"Citation precision {prec:.2f}, gold coverage {cov:.2f}  (n={len(cited)})")
    judged = [x for x in done if x.get("faithful") is not None]
    print("Faithful (LLM judge)            :", pct(sum(x["faithful"] for x in judged), len(judged)))
    with open(f"results/generation_{split}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print(f"saved results/generation_{split}.json")

if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if split == "holdout" and "--final" not in sys.argv:
        sys.exit("Holdout is for the FINAL run only. Add --final if you really mean it.")
    main(split)