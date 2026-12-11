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