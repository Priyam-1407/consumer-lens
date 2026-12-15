"""Grounded answers: query rewrite, refusal, citation filter. LLM provider: Groq (default) or Gemini."""
import os, re, json, time
from dotenv import load_dotenv

load_dotenv(override=True)

PROVIDER = os.environ.get("LLM_PROVIDER", "groq")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
THRESHOLD = 0.40   # low pre-filter only; the real refusal is done by the LLM
REFUSAL = ("This is not covered in the Consumer Protection Act, 2019 text I have. "
           "Please consult a lawyer or your local Consumer Commission.")

REWRITE_SYSTEM = (
    "Rewrite the user's consumer question (it may be Hinglish or informal) as a short "
    "English search query using formal terms from India's Consumer Protection Act, 2019, "
    "such as: defect, deficiency in service, unfair trade practice, refund, replacement, "
    "compensation, District Commission, complaint, limitation period, product liability, "
    "misleading advertisement, spurious goods. Output ONLY the query. Do not answer the "
    "question and do not add facts. Do not add concepts the user did not mention "
    "(for example, do not add \"compensation\" unless they ask about it).")

SYSTEM = """You answer questions ONLY using the numbered excerpts of the Consumer Protection Act, 2019 provided.
Rules:
1. Use ONLY the excerpts. Never use outside legal knowledge.
2. Every claim must be followed by its section, like [Section 39].
3. If the excerpts do not contain the answer, set "refused": true.
4. If the excerpts answer only part of the question, answer that part and say in "missing" what the excerpts do not cover.
5. Reply in the user's language style (English or Hinglish), in simple words.
6. This is information from the Act, not legal advice.
7. Do not reclassify the user's facts into a legal category (for example, do not call expired goods "hazardous") unless an excerpt explicitly does so. Say which provision may apply and state its condition.
8. If the question is written in Hinglish (Hindi in Roman letters), answer in simple Hinglish.
Return JSON: {"answer": str, "citations": [section numbers as integers], "refused": bool, "missing": str}"""


def _call_groq(contents, system, json_mode):
    from groq import Groq
    kwargs = dict(model=GROQ_MODEL, temperature=0,
                  messages=[{"role": "system", "content": system},
                            {"role": "user", "content": contents}])
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = Groq(api_key=os.environ["GROQ_API_KEY"]).chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


_gem = None
def _call_gemini(contents, system, json_mode):
    global _gem
    from google import genai
    from google.genai import types
    if _gem is None:
        _gem = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    cfg = dict(system_instruction=system, temperature=0)
    if json_mode:
        cfg["response_mime_type"] = "application/json"
    resp = _gem.models.generate_content(
        model=GEMINI_MODEL, contents=contents, config=types.GenerateContentConfig(**cfg))
    return resp.text or ""


def _call(contents, system, json_mode=False):
    for attempt in range(3):
        try:
            if PROVIDER == "groq":
                return _call_groq(contents, system, json_mode)
            return _call_gemini(contents, system, json_mode)
        except Exception as e:
            code = getattr(e, "code", None) or getattr(e, "status_code", None)
            if attempt == 2 or (code and 400 <= code < 500 and code != 429):
                raise
            time.sleep(3 * (attempt + 1))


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
            "rewritten_query": rewritten, "context": ctx}
    
    