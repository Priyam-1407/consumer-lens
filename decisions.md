# Decisions and mistakes log

Format: date | what I decided or what went wrong | why / how I fixed it

## 2026-12-11
- Project name: ConsumerLens (English-first, since the audience is international).
- No vector DB: ~300 chunks, so precomputed embeddings in a .npy file are enough.
- Table of contents lines look like section headings ("50. Review by State Commission..."). Fixed by requiring the ".—" after the title, which only real headings have.
- Section numbers are accepted only in sequence (n must follow n-1). Result: exactly 107 sections found, matching the Act.
- Section 2 definitions split by numbered clause (47 clauses). Nested (i)/(a) sub-points stay inside the parent clause.
- Windows default encoding (cp1252) failed to read the UTF-8 JSON with curly quotes. Fixed with explicit encoding="utf-8" on every open().
- Earlier I assumed 48 definitions; the actual count in the PDF is 47. Verified by the code, not by memory.
- Result: 153 chunks (107 sections, Section 2 expanded to 47), median 501 chars, max 8100.
- Longest chunks (S38 8100 chars, S2(47) 6761) are genuinely long content, not split errors. Kept as is (within BGE-M3's 8192-token limit). Revisit only if dev retrieval fails on them.
- Dev results (n=14 answerable, indicative only): A0 hit@5 0.86 → A1 0.93; Hinglish 0.60 → 0.80. Splitting Section 2 helped; difference is one or two questions.
- Header vs no header (A1 vs A2): same hit@5 (0.93), MRR 0.81 vs 0.77. Not a clear win.
- Hybrid A3: hit@5 1.00 (fixed q13), but multi_section recall dropped 1.00 → 0.79 and MRR 0.81 → 0.79. Mixed result; not assumed better.
- Top dense score: answerable min 0.51 / median 0.65; out-of-scope 0.51-0.52 (n=2). Overlap, so a similarity threshold alone cannot separate them; need LLM refusal too and more out-of-scope questions.
- evaluate.py was empty at first (setup stub), so it ran silently; a pasted f-string was split across lines (SyntaxError). Fixed both.