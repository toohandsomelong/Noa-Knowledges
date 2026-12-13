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
python -m kgrag.web                                   # FastAPI app, needs artifacts/kg/index
```

## Web pipeline buttons

The Settings page has a **Pipeline** section:

- **Export documents** — runs `python -m kgrag.export_docs` in a subprocess, streams
  progress, and summarizes `data/processed/docs_manifest.jsonl`.
- **Rebuild graph** — parses the source TXT, writes `structural_graph.graphml` and
  `stats.json`, then regenerates walks for the selected walk type.
- **Verbalize walks** — rewrites each walk as one Vietnamese sentence using DeepSeek
  (default) or Ollama, writing `verbalizations.jsonl` and `verbalize_stats.json`.
- **Reindex** — rebuilds walks and the FAISS index.

Order: **Rebuild graph → Verbalize → Reindex**. Long tasks run in the background;
the UI polls `/api/jobs/{id}` for status. Export runs in a subprocess so Docling
failures do not take down the web server and its GPU memory is released on exit.
The web app now starts even if the default index is missing.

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
document (0)
  chapter (1)        Chương I
    article (2)      Điều 1.
      clause (3)     1. / 1: / 1)
        point (4)    a) / a. / (a) / A)
          subpoint (5)  - / – / + / *
            table (6)
              table_row (7)
