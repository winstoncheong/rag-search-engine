import argparse

try:
    # Script mode (`uv run cli/evaluation_cli.py ...`):
    # sys.path[0] is cli/, so `lib` == cli/lib. Canonical location.
    from lib.evaluation import evaluate_precision
except ImportError:
    # Module mode (`python -m cli.evaluation_cli ...`):
    # sys.path[0] is the project root, so `cli.lib` is the package.
    from cli.lib.evaluation import evaluate_precision  # type: ignore[no-redef]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation CLI")
    parser.add_argument("--limit", type=int, default=5, help="Results per query (k)")

    args = parser.parse_args()
    evaluate_precision(args.limit)


if __name__ == "__main__":
    main()
