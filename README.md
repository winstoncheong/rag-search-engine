# RAG Search Engine

A movie search engine built from scratch while following Boot.dev's
[Learn Retrieval Augmented Generation](https://www.boot.dev/courses/learn-retrieval-augmented-generation)
course — from simple keyword search up to a full retrieval-augmented
generation pipeline with reranking, evaluation, and multimodal search.

All CLI lessons are implemented and submitted (the Boot.dev CLI
reports no CLI lessons remaining). Lesson specs live on
the course site; this repo is the code.

## Data

`data/movies.json` (~26 MB, 5,000 movies) is **not** tracked in git.
Download it before running anything:

```sh
curl -o data/movies.json https://storage.googleapis.com/qvault-webapp-dynamic-assets/course_assets/course-rag-movies.json
```

Tracked data (committed, small):

- `data/stopwords.txt` — the stop-word list (Ch1 source)
- `data/golden_dataset.json` — 10 evaluation queries + relevant titles (Ch9, from the lesson page)
- `data/paddington.jpeg` — test image for image search (Ch12, from the lesson page)

## Setup

Requires [uv](https://docs.astral.sh/uv/) and the [Boot.dev CLI](https://www.boot.dev) (`bootdev login`).
Lessons that need Linux (8.2+) were run in WSL; everything else works
on Windows too.

```sh
uv sync                          # create .venv, install deps (torch, sentence-transformers, openai, ...)
uv run cli/keyword_search_cli.py build   # build the BM25 index into cache/
```

### API keys

LLM features (query enhancement, re-ranking, judging, RAG answers)
prefer the [OpenCode Go](https://opencode.ai/console/go) subscription
and fall back to OpenRouter's free router. Keys resolve in this order:
real environment → project `.env` → `~/.config/api-keys.env`
(a 600-perms file shared across projects, never committed):

```sh
OPENCODE_GO_API_KEY="oc_sk_..."     # Go subscription (primary)
OPENROUTER_API_KEY="sk-or-v1-..."   # free-router fallback
HF_TOKEN="hf_..."                   # Hugging Face (rate limits, no warnings)
```

`.env` (project root) is gitignored and also loaded, for course-style
per-project keys.

## Usage

```sh
# keyword search (BM25 top-5)
uv run cli/keyword_search_cli.py search "furious fast"
uv run cli/keyword_search_cli.py bm25search "furious fast" --limit 5

# semantic search (MiniLM embeddings, cosine similarity)
uv run cli/semantic_search_cli.py search "gods among mortals" --limit 5
uv run cli/semantic_search_cli.py search-chunked "gods among mortals"

# chunking
uv run cli/semantic_search_cli.py chunk "some long text" --chunk-size 200 --overlap 20
uv run cli/semantic_search_cli.py semantic-chunk "First. Second. Third." --max-chunk-size 2 --overlap 1

# hybrid search (BM25 + chunked semantic)
uv run cli/hybrid_search_cli.py weighted-search "bear adventure" --alpha 0.5 --limit 5
uv run cli/hybrid_search_cli.py rrf-search "bear adventure" -k 60 --limit 5

# query enhancement (LLM): spell | rewrite | expand
uv run cli/hybrid_search_cli.py rrf-search "Padington" --enhance spell

# re-ranking: individual | batch | cross_encoder (LLM or TinyBERT)
uv run cli/hybrid_search_cli.py rrf-search "family movie about bears in the woods" --rerank-method individual --limit 3

# LLM judging + debug logging (stderr, stdout untouched)
uv run cli/hybrid_search_cli.py rrf-search "dinosaur" --rerank-method cross_encoder --evaluate --debug

# evaluation over the golden dataset
uv run cli/evaluation_cli.py --limit 5

# RAG: answer, summarize, cite, chat
uv run cli/augmented_generation_cli.py rag "good dinosaur movies for kids"
uv run cli/augmented_generation_cli.py summarize "dinosaur movies" --limit 5
uv run cli/augmented_generation_cli.py citations 'action movie with lasers'
uv run cli/augmented_generation_cli.py question "Who are the main characters in Jurassic Park?"

# multimodal (CLIP) + image-to-text query rewriting
uv run cli/multimodal_search_cli.py verify-image-embedding data/paddington.jpeg
uv run cli/multimodal_search_cli.py image-search data/paddington.jpeg
uv run cli/describe_image_cli.py --image data/paddington.jpeg --query 'bear in London'

# run the current lesson's checks / submit it
bootdev run
bootdev run -s
```

## Caches (`cache/`, gitignored)

Expensive artifacts are built once and reused. All loads are
fingerprint-gated: if inputs or code change what the bytes should be,
the cache rebuilds instead of serving stale vectors.

- `index.pkl`, `docmap.pkl`, `term_frequencies.pkl`, `doc_lengths.pkl` — BM25 index
- `movie_embeddings.npy` — 5,000 full-document MiniLM vectors
- `chunk_embeddings.npy` + `chunk_metadata.json` — 72,909 chunk vectors
  (built resumably: `cache/chunk_embeddings.building.*` checkpoints survive kills)
- `clip_text_embeddings.npy` — 5,000 CLIP text vectors (5m24s cold → ~7s warm)

## Project structure

```text
cli/
  keyword_search_cli.py     # search, build, tf/idf/tfidf/bm25* commands
  semantic_search_cli.py    # verify, embed-*, search, chunk, semantic-chunk, search-chunked
  hybrid_search_cli.py      # normalize, weighted-search, rrf-search (+ --enhance/--rerank-method/--evaluate/--debug)
  evaluation_cli.py         # precision/recall/F1 over the golden set
  augmented_generation_cli.py  # rag, summarize, citations, question
  multimodal_search_cli.py  # verify-image-embedding, image-search (CLIP)
  describe_image_cli.py     # image + text -> rewritten query (vision LLM)
  test_llm.py               # OpenRouter smoke test (Ch7 L2, historical)
  lib/
    keyword_search.py       # InvertedIndex, BM25, TF-IDF
    semantic_search.py      # SemanticSearch, ChunkedSemanticSearch, chunking
    hybrid_search.py        # RRF, weighted fusion, cross-encoder rerank
    llm.py                  # Go/OpenRouter clients, prompts, judge, rerankers
    rag.py                  # retrieve-and-generate, summarize, cite, answer
    evaluation.py           # precision@k, recall@k, F1
    multimodal_search.py    # CLIP text/image search (cached)
    search_utils.py         # dataset loading only
    text_processing.py      # normalize, tokenize, stop words, stemming
data/                       # tracked: stopwords, golden set, test image (movies.json downloaded)
cache/                      # gitignored build artifacts (see above)
```

Conventions: one search loop per backend, new pipeline steps go in
`text_processing.py`, loading stays in `search_utils.py`. `search_dataset()`
returns `list[str]` (titles); `search_movies()` returns `list[dict]`.
The `lib` import in CLIs resolves as `cli/lib` in script mode
(`uv run cli/...`) and `cli.lib` in module mode.

## Dev tooling

```sh
uv run ruff check        # lint
uv run ruff format       # format
uv run ty check          # type check
```
