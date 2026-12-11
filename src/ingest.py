"""PDF -> sections -> chunks.json (sub-clause) and chunks_A0.json (whole sections)."""
import re, json, sys
import pymupdf

PDF = "data/consumer_protection_act_2019.pdf"

# Real heading: "106. Power to Remove Difficulties.—If any ..."
# Title may wrap onto a 2nd line; the TOC has no ".—", so it never matches.
SEC_RE = re.compile(
    r'^[ \t]*(\d{1,3})\.[ \t]+([^\n—–]{2,200}(?:\n[^\n—–]{1,150})?)\.[ \t]*[—–]',
    re.M)
# Definition clause: "(6) “complaint” means"
DEF_RE = re.compile(r'^[ \t]*\((\d{1,2})\)[ \t]+[“"]([^”"]+)[”"]', re.M)


def extract_text(pdf_path):
    doc = pymupdf.open(pdf_path)
    pages = []
    for p in doc:
        t = p.get_text()
        # drop bare page-number lines like "39"
        t = re.sub(r'^[ \t]*\d{1,3}[ \t]*$', '', t, flags=re.M)
        pages.append(t)
    avg = sum(len(p) for p in pages) / max(len(pages), 1)
    print(f"pages={len(pages)} avg_chars/page={avg:.0f}")
    if avg < 200:
        sys.exit("No text layer -> scanned PDF. Needs OCR.")
    return "\n".join(pages)


def clean(s):
    return re.sub(r'\s+', ' ', s).strip()


def split_sections(text):
    """Accept heading n only if it is exactly previous+1 (blocks stray matches)."""
    matches, expected = [], 1
    for m in SEC_RE.finditer(text):
        if int(m.group(1)) == expected:
            matches.append(m)
            expected += 1
    print("sections found:", len(matches), "(expected 107)")
    secs = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        raw = text[m.start():end]
        secs.append({"section": int(m.group(1)),
                     "title": clean(m.group(2)),
                     "raw": raw,            # keep line breaks (needed for Section 2)
                     "text": clean(raw)})
    return secs


def split_definitions(raw):
    ms, expected = [], 1
    for m in DEF_RE.finditer(raw):
        if int(m.group(1)) == expected:
            ms.append(m)
            expected += 1
    print("definition clauses found in Section 2:", len(ms))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(raw)
        out.append({"clause": int(m.group(1)), "term": m.group(2).strip(),
                    "text": clean(raw[m.start():end])})
    return out


def build():
    text = extract_text(PDF)
    secs = split_sections(text)

    # A0: whole sections only
    a0 = [{"id": f"S{s['section']}", "section": s["section"], "title": s["title"],
           "clause_term": None, "header": f"Section {s['section']} {s['title']}",
           "text": s["text"], "kind": "section"} for s in secs]

    # A1/A2: Section 2 split into definition clauses
    chunks = []
    for s in secs:
        if s["section"] == 2:
            for d in split_definitions(s["raw"]):
                chunks.append({
                    "id": f"S2({d['clause']})", "section": 2, "title": "Definitions",
                    "clause_term": d["term"],
                    "header": f"Section 2({d['clause']}) Definitions - \"{d['term']}\"",
                    "text": d["text"], "kind": "subclause"})
        else:
            chunks.append({
                "id": f"S{s['section']}", "section": s["section"], "title": s["title"],
                "clause_term": None, "header": f"Section {s['section']} {s['title']}",
                "text": s["text"], "kind": "section"})

    json.dump(chunks, open("data/chunks.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(a0, open("data/chunks_A0.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    lens = sorted(len(c["text"]) for c in chunks)
    print(f"chunks.json: {len(chunks)} chunks | A0: {len(a0)} chunks")
    print(f"chars min={lens[0]} median={lens[len(lens)//2]} max={lens[-1]}")


if __name__ == "__main__":
    build()
