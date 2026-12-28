# kgrag

## Full rebuild

```bash
python -m kgrag.export_docs                                              # PDF/MD/TXT -> data/processed
python -m kgrag.kg                                                       # graph -> artifacts/kg/structural_graph.graphml
python -m kgrag.walk_retrieve --build-walks --walk-type bfs              # walks -> artifacts/kg/walks.jsonl
python -m kgrag.verbalize                                                # DeepSeek deepseek-flash -> verbalizations.jsonl
python -m kgrag.walk_retrieve --build-index --walk-type bfs --index-mode verbalized
```

## Ask / serve

```bash
python -m kgrag.walk_retrieve --question "Câu hỏi?"   # Ollama-based; uses artifacts/kg/index
python -m kgrag.web                                   # FastAPI app; starts even if the index is missing
```

## Web rebuild

The Settings page has one **Rebuild KG** button under **Knowledge graph**. It opens a modal
with step checkboxes and options:

- **Export documents** — runs `python -m kgrag.export_docs` in a subprocess and summarizes
  `data/processed/docs_manifest.jsonl`.
- **Rebuild graph + walks** — parses the source TXT, writes `structural_graph.graphml`
  and `stats.json`, then regenerates walks for the selected walk type.
- **Verbalize walks** — rewrites each walk with DeepSeek (default) or Ollama and writes
  `verbalizations.jsonl` and `verbalize_stats.json`.
- **Build index** — builds the FAISS index for the selected walk type and mode.

Jobs run in the background; the UI polls `/api/jobs/{id}` and shows the current step.
Export runs in a subprocess so Docling failures do not take down the web server.

The Chat header shows a one-word artifact status (`READY` / `INVALIDATED` / `EMPTY`).
Hover it for Graph / Walks / Index / Verbal details. Index validity is hash-based:
`index_meta.json` stores `graph_hash`, `walks_hash`, and `verbalizations_hash`.
Existing indexes without hashes show `INVALIDATED` until rebuilt.

## Optional variants

```bash
python -m kgrag.walk_retrieve --build-walks --walk-type random
python -m kgrag.walk_retrieve --build-index --walk-type random --index-mode verbalized
python -m kgrag.walk_retrieve --build-index --walk-type bfs --index-mode raw
```

## Traditional RAG

```bash
python -m kgrag.traditional_rag --build-index              # chunks + index -> artifacts/traditional_rag
python -m kgrag.traditional_rag --question "Câu hỏi?"      # Ollama-based
```

The document split:

```text
document (0)
  chapter (1)        Chương I
    article (2)      Điều 1.
      clause (3)     1. / 1: / 1)
        point (4)    a) / a. / (a) / A)
          subpoint (5)  - / – / + / *
            table (6)
              table_row (7)
```

## How retrieval is scored

One question. System finds things first. Then writes one answer.

- traditional RAG: finds top 5 chunks.
- walk retrieval: finds top 5 nodes, and top 5 walks from each node.

Question has correct source — place where answer is written. Score checks if correct source is in the found list. Not checks written answer.

Found source is correct if it is:
- same place;
- small place inside it (point inside clause);
- big place around it (article around clause).

```text
regulation:chuong-ii:dieu-10                         ✓ big place around it
│
└─ regulation:chuong-ii:dieu-10:khoan-4              ✓ same place (correct source)
   │
   ├─ regulation:chuong-ii:dieu-10:khoan-4:diem-c    ✓ small place inside it
   │
   └─ regulation:chuong-ii:dieu-10:khoan-4:diem-e

regulation:chuong-ii:dieu-10:khoan-5                 ✗ different clause
```

`✓` = correct retrieved source. The correct source is the middle line (`...:khoan-4`); the line above contains it, the two lines below are inside it.

Scores:

- `recall@k` — any of first `k` found sources correct? 1 yes, 0 no.
- `full_support_recall@k` — all correct sources question needs in first `k` found sources? 1 yes, 0 no.
- `mrr` — first correct source at 1st gives 1, 2nd gives 0.5, 3rd gives 0.33; never gives 0.

Scores computed for `k = 1, 3, 5, 10`.

Report averages each score over all questions.

### Example

Three questions. Each shows the correct source and the top 5 retrieved sources in rank order.

**Q1.** The correct source: `regulation:chuong-i:dieu-4:khoan-1`

Retrieved:

1. `regulation:chuong-i:dieu-4:khoan-2`
2. `regulation:chuong-i:dieu-4:khoan-1`
3. `regulation:chuong-ii:dieu-11:khoan-5`
4. `regulation:chuong-iv:dieu-24:khoan-4`
5. `regulation:chuong-ii:dieu-10:khoan-4`

- `recall@1 = 0` (1st source wrong)
- `recall@3 = 1` (2nd source correct)
- `recall@5 = 1` (2nd source correct)
- `full_support_recall@5 = 1` (2nd source correct)
- `mrr = 1/2 = 0.5` (2nd source correct)

**Q2.** The correct source: `regulation:chuong-ii:dieu-10:khoan-4`

Retrieved:

1. `regulation:chuong-ii:dieu-10:khoan-4`
2. `regulation:chuong-ii:dieu-9:khoan-7`
3. `regulation:chuong-iv:dieu-30:khoan-1`
4. `regulation:chuong-iii:dieu-12:khoan-4`
5. `regulation:chuong-iv:dieu-24:khoan-4`

- `recall@1 = 1` (1st source correct)
- `recall@3 = 1` (1st source correct)
- `recall@5 = 1` (1st source correct)
- `full_support_recall@5 = 1` (1st source correct)
- `mrr = 1/1 = 1.0` (1st source correct)

**Q3.** The correct source: `regulation:chuong-iii:dieu-13:khoan-3`

Retrieved:

1. `regulation:chuong-iv:dieu-24:khoan-4`
2. `regulation:chuong-ii:dieu-10:khoan-4`
3. `regulation:chuong-iv:dieu-24:khoan-8`
4. `regulation:chuong-iii:dieu-15:khoan-1`
5. `regulation:chuong-ii:dieu-9:khoan-7`

- `recall@1 = 0` (1st source wrong)
- `recall@3 = 0` (first three wrong)
- `recall@5 = 0` (all five wrong)
- `full_support_recall@5 = 0` (no source correct)
- `mrr = 0` (no source correct)

Final report:

| Score | Q1 | Q2 | Q3 | Average |
|---|---:|---:|---:|---:|
| `recall@1` | 0 | 1 | 0 | 0.33 |
| `recall@3` | 1 | 1 | 0 | 0.67 |
| `recall@5` | 1 | 1 | 0 | 0.67 |
| `full_support_recall@5` | 1 | 1 | 0 | 0.67 |
| `mrr` | 0.5 | 1.0 | 0 | 0.5 |
