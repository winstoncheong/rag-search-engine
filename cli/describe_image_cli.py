import argparse

try:
    # Script mode (`uv run cli/describe_image_cli.py ...`):
    # sys.path[0] is cli/, so `lib` == cli/lib. Canonical location.
    from lib.llm import describe_image, get_llm_client
except ImportError:
    # Module mode (`python -m cli.describe_image_cli ...`):
    # sys.path[0] is the project root, so `cli.lib` is the package.
    from cli.lib.llm import (  # type: ignore[no-redef]
        describe_image,
        get_llm_client,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Describe Image CLI")
    parser.add_argument("--image", type=str, required=True, help="Image file path")
    parser.add_argument(
        "--query", type=str, required=True, help="Text query to rewrite"
    )

    args = parser.parse_args()
    content, total_tokens = describe_image(get_llm_client(), args.image, args.query)
    print(f"Rewritten query: {content}")
    print(f"Total tokens:    {total_tokens}")


if __name__ == "__main__":
    main()
