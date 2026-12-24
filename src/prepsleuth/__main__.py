import sys
import traceback


def main() -> int:
    """Python ends a crash with exit code 1, which here means "no recipe fits", so a crash gets another."""
    try:
        from .cli import main as run

        return run()
    except Exception:
        traceback.print_exc()
        print("prepsleuth: this is a bug, please report it", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
