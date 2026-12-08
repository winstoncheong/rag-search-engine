import argparse

try:
    # Script mode (`uv run cli/keyword_search_cli.py ...`):
    # sys.path[0] is cli/, so `lib` == cli/lib.
    from lib.search_utils import search_dataset
except ImportError:
    # Module mode (`python -m cli.keyword_search_cli ...`):
    # sys.path[0] is the project root, so `cli.lib` is the package.
    from cli.lib.search_utils import search_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            results = search_dataset(args.query)
            for i, v in enumerate(results[:5], start=1):
                title = v["title"] if isinstance(v, dict) else v
                print(f"{i}. {title}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
