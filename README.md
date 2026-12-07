# Ruang Editorial

A first, open-source-ready prototype for academic editorial assistance. Paste a draft, select an academic style, discipline and editing intensity, protect domain terms, and review the suggested edit and word-level changes. Designed to help writers learn and retain control of their work, not to determine authorship or evade academic rules.

## Run locally

Requires Python 3.10+ and an OpenAI-compatible chat-completions endpoint. Install dependencies and a similarity model into a local model cache before starting:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-local-models.txt
# Download once, in a network-enabled environment; use a model appropriate to your language/domain.
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
export SIMILARITY_MODEL=sentence-transformers/all-MiniLM-L6-v2
export EDITOR_API_BASE=https://your-provider.example/v1
export EDITOR_MODEL=your-model-name
export EDITOR_API_KEY=your-key # omit for providers that do not require one
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000. The API loads the similarity model from local files only and refuses to produce an edit if it is unavailable. The example model is a general-purpose English model, **not** SPECTER2; evaluate the model and threshold for your corpus and language. It may download weights during the explicit setup command. For optional NER/noun-phrase extraction install a compatible spaCy model and set `SPACY_MODEL` (for example, `en_core_web_sm`). No scientific NER model is bundled. The UI works without configuration, but editing requires both models to be configured. `/api/status` reports readiness.

For development tests: `pip install pytest httpx` then `python -m pytest -q`.

## Pipeline and limitations

1. Regex protects common author-year and numeric citations, numbers, URLs and manually supplied terms with placeholders. An optional spaCy model adds named entities and multiword noun chunks. Extraction is incomplete and patterns do not cover every citation format; add important terms manually.
2. The model receives discipline-specific instructions to protect relevant terminology and claims, and to adapt paragraph structure with a light or deep editing setting. These instructions are not clinical validation or medical advice, and they do not guarantee domain correctness. Academic style is independent of discipline and intensity: clear academic (the default, suitable for university assignments), formal academic, or clear explanatory. All styles instruct the model to keep the writer’s voice, level, confidence and scope, without adding expertise, ornate language or stronger claims. This is prompt guidance, not a guaranteed or objectively measured level; the writer must review the result. Proposition extraction and fluency assessment are prompted, not independent verified modules; no deterministic grammar or hallucination check is provided.
3. If curated examples exist, the prompt receives up to five pre-2022 excerpts for the chosen discipline. This is **local discipline filtering**, not semantic RAG or automatic retrieval, and the bundled corpus is empty. No reference text is fabricated. Operators may populate `data/references.json` with objects containing `discipline` (`general`, `medicine`, `biomedicine`, `psychology`, `psychiatry`, `nursing`, `public-health`, `pharmacy`, `dentistry`, `computer-science`, or `economics`), integer `year`, `title`, `url`, `license`, and `excerpt`. Independently verify peer-review status, provenance, permission and applicable licence before adding excerpts; the software does not verify those claims. Avoid adding sensitive or copyrighted material without permission.
4. Each candidate must retain each placeholder exactly once and preserve numerical values. The server restores placeholders and rejects candidates with cosine similarity below 0.90, retrying at most three times. A single whole-document embedding can miss negation, reversed relations, fabricated claims and changed citations not matched by the regex. Similarity is **not** proof of factual preservation, authorship, fluency or zero grammatical degradation. Always review every change and source, especially for high-stakes work.

The configured editorial provider receives the draft (with detected spans masked) and any supplied reference excerpts. Masking is not anonymisation. Do not submit confidential, sensitive or personal information unless your provider and institutional policies permit it. Model API keys stay on the server; the prototype has no authentication, persistence, rate limiting or production security hardening. Use it locally or add those controls before public deployment.

Original writing-guidance notes are in [docs/panduan-penulisan.md](docs/panduan-penulisan.md). This project draws conceptual inspiration from [StealthHumanizer](https://github.com/Polybeesnetwork/StealthHumanizer), [untell](https://github.com/Polybeesnetwork/untell), [humanizer-skill](https://github.com/Aboudjem/humanizer-skill) and [humanize](https://github.com/harshaneel/humanize). No source code or excerpts from them are bundled.

## Vercel deployment

The Vercel configuration deploys FastAPI and the UI together. The lightweight `requirements.txt` excludes local ML models. Configure these server-side environment variables in the Vercel dashboard for the intended environment, then redeploy:

- `EDITOR_API_BASE`: OpenAI-compatible API base URL, ending in `/v1`.
- `EDITOR_MODEL`: a chat-completions model supported by that provider.
- `EDITOR_API_KEY`: provider key if required (mark sensitive).
- `EMBEDDING_API_BASE`: OpenAI-compatible embedding API base URL, ending in `/v1`.
- `EMBEDDING_MODEL`: a suitable embedding model supported by that provider.
- `EMBEDDING_API_KEY`: embedding provider key if required (mark sensitive).

Use HTTPS endpoints from trusted providers. The editorial provider receives the masked draft and the embedding provider receives the full original and revised drafts. Never put API keys in frontend code or submit sensitive text without authorization. Providers may bill for usage. The remote model path is configured at startup and validates each candidate; malformed responses or outages fail closed. Endpoint configuration is not a live health check. Similarity remains an imperfect signal: it does not guarantee semantic preservation. Use Vercel deployment protection or add authentication and rate limits before exposing a deployment publicly.
