from __future__ import annotations

import argparse
from pathlib import Path

from eliza.core import ElizaScript


def main() -> None:
    parser = argparse.ArgumentParser(description="ELIZA 2.0 development console")
    parser.add_argument("--script", default="data/scripts/tape.200")
    args = parser.parse_args()
    script_path = Path(args.script)
    if not script_path.exists():
        raise SystemExit(f"ELIZA script not found: {script_path.resolve()}")
    engine = ElizaScript.from_file(script_path)
    print(engine.initial)
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if line.lower() in {"/quit", "/exit"}:
            print("Goodbye.")
            break
        print(engine.respond(line))


if __name__ == "__main__":
    main()
