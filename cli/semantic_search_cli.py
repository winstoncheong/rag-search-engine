import argparse

try:
    # Script mode (`uv run cli/semantic_search_cli.py ...`):
    # sys.path[0] is cli/, so `lib` == cli/lib. Canonical location.
    from lib.semantic_search import (
        chunk_text,
        embed_chunks,
        embed_query_text,
        embed_text,
        search_chunked,
        semantic_chunk_text,
        semantic_search,
        verify_embeddings,
        verify_model,
    )
except ImportError:
    # Module mode (`python -m cli.semantic_search_cli ...`):
    # sys.path[0] is the project root, so `cli.lib` is the package.
    from cli.lib.semantic_search import (  # type: ignore[no-redef]
        chunk_text,
        embed_chunks,
        embed_query_text,
        embed_text,
        search_chunked,
        semantic_chunk_text,
        semantic_search,
        verify_embeddings,
        verify_model,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify the embedding model loads")
    subparsers.add_parser(
        "verify-embeddings", help="Build or load the movie embeddings"
    )

    subparsers.add_parser("embed-chunks", help="Build or load the chunk embeddings")

    embed_parser = subparsers.add_parser(
        "embed-text", help="Generate an embedding for a single text input"
    )
    embed_parser.add_argument("text", type=str, help="Text to embed")

    query_parser = subparsers.add_parser(
        "embed-query", help="Generate an embedding for a search query"
    )
    query_parser.add_argument("query", type=str, help="Search query to embed")

    search_parser = subparsers.add_parser("search", help="Search movies by meaning")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results"
    )

    chunk_parser = subparsers.add_parser(
        "chunk", help="Split text into fixed-size word chunks"
    )
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument(
        "--chunk-size", type=int, default=200, help="Words per chunk"
    )
    chunk_parser.add_argument(
        "--overlap", type=int, default=0, help="Words shared between chunks"
    )

    chunked_parser = subparsers.add_parser(
        "search-chunked", help="Search movies by chunked meaning"
    )
    chunked_parser.add_argument("query", type=str, help="Search query")
    chunked_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results"
    )

    semantic_parser = subparsers.add_parser(
        "semantic-chunk", help="Split text into sentence chunks"
    )
    semantic_parser.add_argument("text", type=str, help="Text to chunk")
    semantic_parser.add_argument(
        "--max-chunk-size", type=int, default=4, help="Sentences per chunk"
    )
    semantic_parser.add_argument(
        "--overlap", type=int, default=0, help="Sentences shared between chunks"
    )

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()

        case "verify-embeddings":
            verify_embeddings()

        case "embed-chunks":
            embed_chunks()

        case "embed-text":
            embed_text(args.text)

        case "embed-query":
            embed_query_text(args.query)

        case "search":
            semantic_search(args.query, args.limit)

        case "search-chunked":
            search_chunked(args.query, args.limit)

        case "chunk":
            chunks = chunk_text(args.text, args.chunk_size, args.overlap)
            print(f"Chunking {len(args.text)} characters")
            for i, c in enumerate(chunks, start=1):
                print(f"{i}. {c}")

        case "semantic-chunk":
            chunks = semantic_chunk_text(args.text, args.max_chunk_size, args.overlap)
            print(f"Semantically chunking {len(args.text)} characters")
            for i, c in enumerate(chunks, start=1):
                print(f"{i}. {c}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
