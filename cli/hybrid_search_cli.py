import argparse
import sys

try:
    # Script mode (`uv run cli/hybrid_search_cli.py ...`):
    # sys.path[0] is cli/, so `lib` == cli/lib. Canonical location.
    from lib.hybrid_search import (
        HybridSearch,
        normalize_scores,
        rerank_cross_encoder,
    )
    from lib.llm import (
        correct_spelling,
        expand_query,
        get_llm_client,
        judge_results,
        rerank_batch,
        rerank_individual,
        rewrite_query,
    )
    from lib.search_utils import load_movies
except ImportError:
    # Module mode (`python -m cli.hybrid_search_cli ...`):
    # sys.path[0] is the project root, so `cli.lib` is the package.
    from cli.lib.hybrid_search import (  # type: ignore[no-redef]
        HybridSearch,
        normalize_scores,
        rerank_cross_encoder,
    )
    from cli.lib.llm import (  # type: ignore[no-redef]
        correct_spelling,
        expand_query,
        get_llm_client,
        judge_results,
        rerank_batch,
        rerank_individual,
        rewrite_query,
    )
    from cli.lib.search_utils import load_movies  # type: ignore[no-redef]


def _rank(value: int | None) -> str:
    return str(value) if value is not None else "N/A"


def _dlog(enabled: bool, message: str) -> None:
    if enabled:
        print(f"DEBUG: {message}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser(
        "normalize", help="Min-max normalize a list of scores"
    )
    normalize_parser.add_argument(
        "scores", nargs="*", type=float, help="Scores to normalize"
    )

    weighted_parser = subparsers.add_parser(
        "weighted-search", help="Hybrid search with alpha weighting"
    )
    weighted_parser.add_argument("query", type=str, help="Search query")
    weighted_parser.add_argument(
        "--alpha", type=float, default=0.5, help="Weight for BM25 vs semantic"
    )
    weighted_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results"
    )

    rrf_parser = subparsers.add_parser(
        "rrf-search", help="Hybrid search with Reciprocal Rank Fusion"
    )
    rrf_parser.add_argument("query", type=str, help="Search query")
    rrf_parser.add_argument("-k", type=int, default=60, help="RRF k parameter")
    rrf_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results"
    )
    rrf_parser.add_argument(
        "--enhance",
        type=str,
        choices=["spell", "rewrite", "expand"],
        help="Query enhancement method",
    )
    rrf_parser.add_argument(
        "--rerank-method",
        type=str,
        choices=["individual", "batch", "cross_encoder"],
        help="Re-ranking method",
    )
    rrf_parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Judge the displayed results with the LLM (0-3)",
    )
    rrf_parser.add_argument(
        "--debug",
        action="store_true",
        help="Log each pipeline stage to stderr",
    )

    args = parser.parse_args()

    match args.command:
        case "normalize":
            for score in normalize_scores(args.scores):
                print(f"* {score:.4f}")

        case "weighted-search":
            search = HybridSearch(load_movies())
            results = search.weighted_search(args.query, args.alpha, args.limit)
            for i, doc in enumerate(results[: args.limit], start=1):
                print(f"{i}. {doc['title']}")
                print(f"  Hybrid Score: {doc['hybrid_score']:.3f}")
                print(
                    f"  BM25: {doc['bm25_score']:.3f}, "
                    f"Semantic: {doc['semantic_score']:.3f}"
                )
                print(f"  {doc['document']}...")

        case "rrf-search":
            query = args.query
            _dlog(args.debug, f"original query: '{query}'")
            if args.enhance in ("spell", "rewrite", "expand"):
                client = get_llm_client()
                if args.enhance == "spell":
                    enhanced = correct_spelling(client, query) or query
                elif args.enhance == "rewrite":
                    enhanced = rewrite_query(client, query) or query
                else:
                    terms = expand_query(client, query)
                    enhanced = f"{query} {terms}".strip() if terms else query
                print(f"Enhanced query ({args.enhance}): '{query}' -> '{enhanced}'\n")
                _dlog(
                    args.debug, f"query after {args.enhance} enhancement: '{enhanced}'"
                )
                query = enhanced
            search = HybridSearch(load_movies())
            displayed: list[dict] = []
            if args.rerank_method in ("individual", "batch", "cross_encoder"):
                method = args.rerank_method
                print(f"Re-ranking top {args.limit} results using {method} method...")
                results = search.rrf_search(query, args.k, args.limit * 5)[
                    : args.limit * 5
                ]
                if args.debug:
                    _dlog(
                        args.debug,
                        f"RRF top {min(10, len(results))} of {len(results)}:",
                    )
                    for i, r in enumerate(results[:10], start=1):
                        _dlog(
                            args.debug,
                            f"  {i}. {r['title']} (rrf={r['rrf_score']:.4f}, "
                            f"bm25={_rank(r['bm25_rank'])}, sem={_rank(r['semantic_rank'])})",
                        )
                print(f"Reciprocal Rank Fusion Results for '{query}' (k={args.k}):\n")
                if method == "individual":
                    reranked = rerank_individual(get_llm_client(), query, results)
                    displayed = [doc for doc, _ in reranked[: args.limit]]
                    for i, (doc, score) in enumerate(reranked[: args.limit], start=1):
                        print(f"{i}. {doc['title']}")
                        print(f"   Re-rank Score: {score:.3f}/10")
                        print(f"   RRF Score: {doc['rrf_score']:.3f}")
                        print(
                            f"   BM25 Rank: {_rank(doc['bm25_rank'])}, "
                            f"Semantic Rank: {_rank(doc['semantic_rank'])}"
                        )
                        print(f"   {doc['document']}...")
                elif method == "batch":
                    ordered = rerank_batch(get_llm_client(), query, results)
                    displayed = ordered[: args.limit]
                    for i, doc in enumerate(ordered[: args.limit], start=1):
                        print(f"{i}. {doc['title']}")
                        print(f"   Re-rank Rank: {i}")
                        print(f"   RRF Score: {doc['rrf_score']:.3f}")
                        print(
                            f"   BM25 Rank: {_rank(doc['bm25_rank'])}, "
                            f"Semantic Rank: {_rank(doc['semantic_rank'])}"
                        )
                        print(f"   {doc['document']}...")
                else:
                    rescored = rerank_cross_encoder(query, results)
                    displayed = [doc for doc, _ in rescored[: args.limit]]
                    for i, (doc, score) in enumerate(rescored[: args.limit], start=1):
                        print(f"{i}. {doc['title']}")
                        print(f"   Cross Encoder Score: {score:.3f}")
                        print(f"   RRF Score: {doc['rrf_score']:.3f}")
                        print(
                            f"   BM25 Rank: {_rank(doc['bm25_rank'])}, "
                            f"Semantic Rank: {_rank(doc['semantic_rank'])}"
                        )
                        print(f"   {doc['document']}...")
            else:
                results = search.rrf_search(query, args.k, args.limit)
                displayed = results[: args.limit]
                if args.debug:
                    _dlog(
                        args.debug,
                        f"RRF top {min(10, len(results))} of {len(results)}:",
                    )
                    for i, r in enumerate(results[:10], start=1):
                        _dlog(
                            args.debug,
                            f"  {i}. {r['title']} (rrf={r['rrf_score']:.4f}, "
                            f"bm25={_rank(r['bm25_rank'])}, sem={_rank(r['semantic_rank'])})",
                        )
                for i, doc in enumerate(results[: args.limit], start=1):
                    print(f"{i}. {doc['title']}")
                    print(f"  RRF Score: {doc['rrf_score']:.3f}")
                    print(
                        f"  BM25 Rank: {_rank(doc['bm25_rank'])}, "
                        f"Semantic Rank: {_rank(doc['semantic_rank'])}"
                    )
                    print(f"  {doc['document']}...")

            if args.evaluate and displayed:
                scores = judge_results(get_llm_client(), query, displayed)
                for i, (doc, score) in enumerate(zip(displayed, scores), start=1):
                    print(f"{i}. {doc['title']}: {score}/3")

            if args.debug and displayed:
                _dlog(args.debug, "final results:")
                for i, doc in enumerate(displayed, start=1):
                    _dlog(args.debug, f"  {i}. {doc['title']}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
