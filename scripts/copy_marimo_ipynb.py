"""
For each staged marimo notebook, copy __marimo__/<name>.ipynb next to it.
Fails the commit if a snapshot is missing.
"""

import shutil
import subprocess
import sys
from pathlib import Path


def main(paths: list[str]) -> int:
    missing = []
    for nb in map(Path, paths):
        snapshot = nb.parent / "__marimo__" / nb.with_suffix(".ipynb").name
        if not snapshot.exists():
            missing.append(f"  {nb}  (expected {snapshot})")
            continue

        if snapshot.stat().st_mtime < nb.stat().st_mtime:
            print(f"warning: snapshot older than notebook, outputs may be stale: {snapshot}")

        dest = nb.with_suffix(".ipynb")          # next to the marimo file
        shutil.copy2(snapshot, dest)
        subprocess.run(["git", "add", str(dest)], check=True)
        print(f"copied {snapshot} -> {dest}")

    if missing:
        print("error: no ipynb snapshot found for:\n" + "\n".join(missing))
        print("enable it in marimo: notebook settings (gear icon) -> Exporting outputs -> ipynb, then save.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
