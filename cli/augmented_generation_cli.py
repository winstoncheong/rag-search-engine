import argparse

try:
    # Script mode (`uv run cli/augmented_generation_cli.py ...`):
    # sys.path[0] is cli/, so `lib` == cli/lib. Canonical location.
    from lib.rag import retrieve_and_generate
except ImportError:
    # Module mode (`python -m cli.augmented_generation_cli ...`):
    # sys.path[0] is the project root, so `cli.lib` is the package.
    from cli.lib.rag import retrieve_and_generate  # type: ignore[no-redef]


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    args = parser.parse_args()

    match args.command:
        case "rag":
            results, answer = retrieve_and_generate(args.query)
            print("Search Results:")
            for doc in results:
                print(f"- {doc['title']}")
            print("\nRAG Response:")
            print(answer)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
