"""Grounded answers with Gemini: query rewrite, refusal, citation filter."""
import os, re, json, time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")   # check current name in AI Studio
THRESHOLD = 0.40   # low pre-filter only; real refusal is done by the LLM
REFUSAL = ("This is not covered in the Consumer Protection Act, 2019 text I have. "
           "Please consult a lawyer or your local Consumer Commission.")

REWRITE_SYSTEM = (
    "Rewrite the user's consumer question (it may be Hinglish or informal) as a short "
    "English search query using formal terms from India's Consumer Protection Act, 2019, "
    "such as: defect, deficiency in service, unfair trade practice, refund, replacement, "
    "compensation, District Commission, complaint, limitation period, product liability, "
    "misleading advertisement, spurious goods. Output ONLY the query. Do not answer the "
    "question and do not add facts.")

SYSTEM = """You answer questions ONLY using the numbered excerpts of the Consumer Protection Act, 2019 provided.
Rules:
1. Use ONLY the excerpts. Never use outside legal knowledge.
2. Every claim must be followed by its section, like [Section 39].
3. If the excerpts do not contain the answer, set "refused": true.
4. If the excerpts answer only part of the question, answer that part and say in "missing" what the excerpts do not cover.
5. Reply in the user's language style (English or Hinglish), in simple words.
6. This is information from the Act, not legal advice.
Return JSON: {"answer": str, "citations": [section numbers as integers], "refused": bool, "missing": str}"""

_client = None
def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client

def _call(contents, system, json_mode=False):
    cfg = dict(system_instruction=system, temperature=0)
    if json_mode:
        cfg["response_mime_type"] = "application/json"
    for attempt in range(3):
        try:
            resp = _get_client().models.generate_content(
                model=MODEL, contents=contents,
                config=types.GenerateContentConfig(**cfg))
            return resp.text or ""
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))

def rewrite_query(q):
    try:
        return _call(q, REWRITE_SYSTEM).strip() or q
    except Exception:
        return q

def _to_int(s):
    m = re.search(r"\d+", str(s))
    return int(m.group()) if m else None

def _refusal(retrieved=None, rewritten=None):
    return {"answer": REFUSAL, "citations": [], "refused": True, "missing": "",
            "retrieved": retrieved or [], "rewritten_query": rewritten}

def answer(question, retriever, k=6, rewrite=True):
    _, top = retriever.search(question, k=1)       # top similarity on the ORIGINAL question
    if top < THRESHOLD:
        return _refusal()

    rewritten = rewrite_query(question) if rewrite else None
    search_q = f"{question} {rewritten}" if rewritten else question
    results, _ = retriever.search(search_q, k=k)
    retrieved = sorted({c["section"] for c, _ in results})

    ctx = "\n\n".join(f"[Section {c['section']}] {c['header']}\n{c['text']}" for c, _ in results)
    raw = _call(f"EXCERPTS:\n{ctx}\n\nQUESTION: {question}", SYSTEM, json_mode=True)
    try:
        out = json.loads(raw)
    except json.JSONDecodeError:
        return _refusal(retrieved, rewritten)

    cites = sorted({x for x in map(_to_int, out.get("citations", [])) if x in retrieved})
    if out.get("refused") or not cites:             # no valid source -> no answer
        return _refusal(retrieved, rewritten)
    return {"answer": out.get("answer", ""), "citations": cites, "refused": False,
            "missing": out.get("missing", ""), "retrieved": retrieved,
            "rewritten_query": rewritten}