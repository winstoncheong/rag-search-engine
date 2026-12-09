import argparse

try:
    # Script mode (`uv run cli/semantic_search_cli.py ...`):
    # sys.path[0] is cli/, so `lib` == cli/lib. Canonical location.
    from lib.semantic_search import verify_model
except ImportError:
    # Module mode (`python -m cli.semantic_search_cli ...`):
    # sys.path[0] is the project root, so `cli.lib` is the package.
    from cli.lib.semantic_search import verify_model  # type: ignore[no-redef]


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify the embedding model loads")

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
