from __future__ import annotations
import argparse
from pathlib import Path
from eliza.session import ElizaSession

def main():
    parser = argparse.ArgumentParser(description="ELIZA 2.0 integrated console")
    parser.add_argument("--script", default="data/scripts/doctor_1966.txt")
    parser.add_argument("--memory", default="data/eliza_memory.sqlite3")
    parser.add_argument("--checkpoint", default=None,
                        help="Optional trained from-scratch generative brain checkpoint")
    args = parser.parse_args()
    if not Path(args.script).exists():
        raise SystemExit(f"ELIZA script not found: {Path(args.script).resolve()}")
    session = ElizaSession(args.script, args.memory, args.checkpoint)
    print(session.engine.initial)
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if line.lower() in {"/quit", "/exit"}:
            print("Goodbye.")
            break
        print(session.reply(line))

if __name__ == "__main__":
    main()
