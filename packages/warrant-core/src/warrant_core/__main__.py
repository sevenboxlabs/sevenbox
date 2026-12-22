# Copyright 2026 Julian Montana. Licensed under the Apache License 2.0.
"""python -m warrant_core sevenbox.db"""
import sys

from .verify import count_records, verify_store


def main(argv) -> int:
    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        print("usage: python -m warrant_core <store.db>")
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    path = argv[0]
    try:
        problems = list(verify_store(path))
        records = count_records(path)
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    for problem in problems:
        print(f"{problem.record_id}  {problem.reason}")
    print(f"{path}: {records} record{'s' if records != 1 else ''}, "
          f"{len(problems)} problem{'s' if len(problems) != 1 else ''}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
