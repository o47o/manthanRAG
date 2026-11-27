#!/usr/bin/env python3
"""List the differences between this product and the Manthan platform's RAG code.

    python3 scripts/parity_check.py /path/to/manthan-platform

Reads both trees, changes nothing. Why each known difference exists: docs/PARITY.md.
"""
import difflib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "backend"
ENGINE = "Agents/RAG/backend"
# standalone file -> platform file, where the two live in different places
MOVED = {
    "app/services/scope/doc_scope.py": "backend/app/services/doc_scope.py",
    "app/services/scope/doc_picker.py": "backend/app/services/doc_picker.py",
    "app/services/scope/glossary.py": "backend/app/agents/glossary_node.py",
    "app/services/scope/passages.py": "backend/app/agents/raven_node.py",
    "app/wiki_vault/vault.py": "backend/app/wiki_vault/vault.py",
}
REWRITTEN = {"app/services/scope/glossary.py", "app/services/scope/passages.py"}  # ports, not copies


def changed(a: Path, b: Path) -> int:
    la, lb = (p.read_text(encoding="utf-8").splitlines() for p in (a, b))
    return sum(1 for x in difflib.unified_diff(la, lb, n=0, lineterm="")
               if x[:1] in "+-" and x[:3] not in ("+++", "---"))


def main() -> int:
    if len(sys.argv) != 2 or not (Path(sys.argv[1]) / ENGINE).is_dir():
        print(__doc__)
        return 2
    platform = Path(sys.argv[1])
    engine = platform / ENGINE
    ours = {str(p.relative_to(HERE)) for p in (HERE / "app").rglob("*.py")}
    theirs = {str(p.relative_to(engine)) for p in (engine / "app").rglob("*.py")}
    same = 0
    print("CHANGED (lines)")
    for f in sorted(ours & theirs):
        n = changed(engine / f, HERE / f)
        same += n == 0
        if n:
            print(f"  {n:5d}  {f}")
    print("\nPORTED FROM THE PLATFORM BACKEND (lines)")
    for f, src in MOVED.items():
        if not (HERE / f).exists() or not (platform / src).exists():
            print(f"  MISSING  {f} <- {src}")
        elif f in REWRITTEN:
            print(f"   port  {f} <- {src}")
        else:
            print(f"  {changed(platform / src, HERE / f):5d}  {f} <- {src}")
    print("\nONLY HERE")
    for f in sorted(ours - theirs - set(MOVED)):
        print(f"         {f}")
    print("\nONLY ON THE PLATFORM ENGINE")
    for f in sorted(theirs - ours):
        print(f"         {f}")
    print(f"\n{same} shared files are identical.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
