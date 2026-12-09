import argparse

try:
    # Script mode (`uv run cli/augmented_generation_cli.py ...`):
    # sys.path[0] is cli/, so `lib` == cli/lib. Canonical location.
    from lib.rag import (
        answer_question,
        answer_with_citations,
        retrieve_and_generate,
        summarize_results,
    )
except ImportError:
    # Module mode (`python -m cli.augmented_generation_cli ...`):
    # sys.path[0] is the project root, so `cli.lib` is the package.
    from cli.lib.rag import (  # type: ignore[no-redef]
        answer_question,
        answer_with_citations,
        retrieve_and_generate,
        summarize_results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summarize_parser = subparsers.add_parser(
        "summarize", help="Summarize RRF search results with the LLM"
    )
    summarize_parser.add_argument("query", type=str, help="Search query")
    summarize_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results"
    )

    citations_parser = subparsers.add_parser(
        "citations", help="Answer with cited sources"
    )
    citations_parser.add_argument("query", type=str, help="Search query")
    citations_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results"
    )

    question_parser = subparsers.add_parser(
        "question", help="Answer a question from search results"
    )
    question_parser.add_argument("question", type=str, help="Question to answer")
    question_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results"
    )

    args = parser.parse_args()

    match args.command:
        case "rag":
            results, answer = retrieve_and_generate(args.query)
            print("Search Results:")
            for doc in results:
                print(f"- {doc['title']}")
            print("\nRAG Response:")
            print(answer)
        case "summarize":
            results, summary = summarize_results(args.query, args.limit)
            print("Search Results:")
            for doc in results:
                print(f"  - {doc['title']}")
            print("\nLLM Summary:")
            print(summary)
        case "citations":
            results, answer = answer_with_citations(args.query, args.limit)
            print("Search Results:")
            for doc in results:
                print(f"  - {doc['title']}")
            print("\nLLM Answer:")
            print(answer)
        case "question":
            results, answer = answer_question(args.question, args.limit)
            print("Search Results:")
            for doc in results:
                print(f"  - {doc['title']}")
            print("\nAnswer:")
            print(answer)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
