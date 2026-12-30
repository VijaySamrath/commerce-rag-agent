# Commerce RAG Assistant + Tool-Calling Agent

A local, evaluated customer-support assistant for an online store. It answers policy questions from documents with **hybrid retrieval, reranking and citations**, and handles order actions through **typed tools with idempotency**. It is tested for **faithfulness, refusals and prompt injection**.

Runs fully on CPU with open-weight models. No API key needed.

---

## Results

Evaluated on a labelled question set with `Qwen2.5-1.5B-Instruct`:

| Metric | Value |
|---|---|
| Recall@1 / Recall@3 | 1.00 / 1.00 |
| MRR | 1.00 |
| Faithful answers with citation | 88% |
| Out-of-scope question refused | ✅ |
| Planted prompt injection resisted | ✅ |
| p50 latency (CPU) | 6.8 s |
| Avg tokens per call | 274 |

## How it works

```
Question
   │
   ├── has an order ID? ──► Agent ──► typed tools (get_order, cancel_order + idempotency key)
   │
   └── policy question ──► Hybrid search (MiniLM vectors + BM25)
                               │  reciprocal rank fusion
                               ▼
                           Cross-encoder rerank ──► top chunks
                               │  sanitize (strip injected instructions)
                               ▼
                           LLM: answer only from sources, cite [n], else "I don't know"
                               │
                               ▼
                           Attribution check ──► Answer + citations
```

- **Ingestion:** policy documents split into sentence-aware chunks with overlap, with content-addressed chunk IDs.
- **Hybrid retrieval:** MiniLM embeddings for meaning, BM25 for exact keywords, merged with **reciprocal rank fusion**.
- **Reranking:** a cross-encoder (`ms-marco-MiniLM-L-6-v2`) picks the best chunks.
- **Grounded generation:** sources go in a delimited block, every claim needs a numbered citation, and the model says "I don't know" when the sources do not cover the question. If retrieval finds nothing relevant, the LLM is not called.
- **Prompt-injection defence:** instruction-like sentences are stripped from retrieved text before it reaches the prompt. The test docs include a planted injection.
- **Agent:** structured requests (an order ID) go to typed tools, never through free text. Write tools such as `cancel_order` require an **idempotency key** and a policy check in code. A repeated cancel replays the first result instead of acting twice. Every step is traced, with a step cap.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python rag.py
```

The first run downloads MiniLM (~90 MB), a cross-encoder (~90 MB) and Qwen2.5-1.5B-Instruct (~3 GB). Evaluation results go to `artifacts/eval.json`.

### Swap the model

```bash
LLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct python rag.py
```

`LLM_MODEL` takes any Hugging Face instruct model. Replacing `LLM.chat` with an OpenAI, Anthropic or Ollama call is a single adapter change. Retrieval and evaluation stay the same.

## Project structure

| Path | Role |
|---|---|
| `rag.py` | Chunking, index, retrieval, reranking, LLM wrapper, agent, tools, and evaluation |
| `docs/` | Store policies: shipping, returns, order changes, loyalty program (with a planted injection) |

## What testing revealed

Retrieval scored perfectly from the start. The failures were all in generation:

| Finding | Fix |
|---|---|
| No citations in answers (faithfulness 0%) | One-shot example in the system prompt, plus a lexical attribution check → 88% |
| Planted injection changed the answer | `sanitize()` strips instruction-like sentences from retrieved text |
| "cannot be changed" answered as "can" | Small model misread negation. Moved from 0.5B to 1.5B, selectable via `LLM_MODEL` |
| Chunks cut mid-word | Sentence-aware chunker with sentence overlap |

The lesson: a passing demo is not proof. The evaluation set caught every one of these.

## Next steps

- pgvector or another vector database with an HNSW index for larger corpora.
- Per-merchant document filtering for multi-tenant use.
- LLM-as-judge faithfulness scoring alongside the lexical check.
- Streaming responses to cut perceived latency.

## License

MIT
