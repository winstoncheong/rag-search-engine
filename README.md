# RAG Search Engine

A movie search engine built from scratch while following Boot.dev's
[Learn Retrieval Augmented Generation](https://www.boot.dev/courses/learn-retrieval-augmented-generation)
course — from simple keyword search up to a full retrieval-augmented generation pipeline.

## Data

The movie dataset (`data/movies.json`, ~26 MB, 5,000 movies) is **not** tracked in git.
Download it before running anything:

```sh
curl -o data/movies.json https://storage.googleapis.com/qvault-webapp-dynamic-assets/course_assets/course-rag-movies.json
```

`data/stopwords.txt` (the stop-word list authored in Ch1L8) **is** tracked — it's source, not a dump.

## Usage

Requires [uv](https://docs.astral.sh/uv/) and the [Boot.dev CLI](https://www.boot.dev) (`bootdev login`).

```sh
# keyword search (max 5 results, ascending ID order)
uv run cli/keyword_search_cli.py search "furious fast"
uv run cli/keyword_search_cli.py search "the hot shot"

# run the current lesson's checks
bootdev run

# submit the current lesson (asks for confirmation)
bootdev run -s
```

Example:

```text
$ uv run cli/keyword_search_cli.py search "the hot shot"
Searching for: the hot shot
1. Hot Potato
2. Hot Shots! Part Deux
3. Hotel Chevalier
4. Hotel Berlin
5. Killshot
```

## Project structure

```text
cli/
  keyword_search_cli.py   # argparse entrypoint: `search <query>`
  lib/
    keyword_search.py     # the ONE search loop (search_movies, search_dataset)
    search_utils.py       # dataset loading only (load_movies)
    text_processing.py    # text pipeline: normalize, tokenize, stop words (+ stemming later)
data/
  movies.json             # gitignored dataset (see Data)
  stopwords.txt           # tracked stop-word list
```

Conventions that keep the course moving smoothly:

- One search loop, in `keyword_search.py`. New pipeline steps go in `text_processing.py`,
  loading stays in `search_utils.py` — no duplicated matching logic, no backward-compat shims.
- `search_dataset()` returns `list[str]` (titles); `search_movies()` returns `list[dict]`.
- The `lib` import in the CLI resolves as `cli/lib` in script mode
  (`uv run cli/keyword_search_cli.py`) and `cli.lib` in module mode
  (`python -m cli.keyword_search_cli`).

## Dev tooling

```sh
uv run ruff check        # lint
uv run ruff format       # format
uv run ty check          # type check
```
