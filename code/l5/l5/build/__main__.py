"""Command line for the build step (used until cli.py carries a ``build`` subcommand).

    python -m l5.build build <state.json> <out.ifc> [--params overrides.json]
    python -m l5.build read <built.ifc> [--out read_back.json]

``build`` writes the IFC and build.json next to it and prints the counts per plan; ``read`` prints
or writes the read-back (model metres and sheet pixels).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ..state import load_state
from .ifc_reader import read_back
from .ifc_writer import build_ifc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m l5.build")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="geometry state (sheet px) -> IFC4")
    b.add_argument("state")
    b.add_argument("out")
    b.add_argument("--params", help="JSON file with overrides of l5/build/params.json")
    r = sub.add_parser("read", help="built IFC -> read-back JSON")
    r.add_argument("ifc")
    r.add_argument("--out")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if a.cmd == "build":
        params = json.loads(Path(a.params).read_text()) if a.params else None
        res = build_ifc(load_state(a.state), a.out, params)
        for p in res.report["plans"]:
            print(json.dumps({"plan": p["plan_id"], "ifc": res.ifc_path, "build_json": res.build_json, **p["counts"]}))
    else:
        rb = read_back(a.ifc)
        txt = json.dumps(rb, indent=1)
        if a.out:
            Path(a.out).write_text(txt)
        else:
            print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
