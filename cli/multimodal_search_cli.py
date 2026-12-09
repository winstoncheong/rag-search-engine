import argparse

try:
    # Script mode (`uv run cli/multimodal_search_cli.py ...`):
    # sys.path[0] is cli/, so `lib` == cli/lib. Canonical location.
    from lib.multimodal_search import verify_image_embedding
except ImportError:
    # Module mode (`python -m cli.multimodal_search_cli ...`):
    # sys.path[0] is the project root, so `cli.lib` is the package.
    from cli.lib.multimodal_search import (  # type: ignore[no-redef]
        verify_image_embedding,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multimodal Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify_parser = subparsers.add_parser(
        "verify-image-embedding", help="Verify image embeddings work"
    )
    verify_parser.add_argument("image_path", type=str, help="Image file to embed")

    args = parser.parse_args()

    match args.command:
        case "verify-image-embedding":
            verify_image_embedding(args.image_path)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
