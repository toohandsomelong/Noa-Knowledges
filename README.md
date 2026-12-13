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
