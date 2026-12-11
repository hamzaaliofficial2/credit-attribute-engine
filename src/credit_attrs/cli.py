"""credit-attrs CLI: generate | load | compute | sql | bench | serve."""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="credit-attrs")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="synthetic bureau -> data/reports.parquet")
    g.add_argument("--consumers", type=int, default=50_000)
    sub.add_parser("load", help="build the Delta archive: one commit per archive month")
    c = sub.add_parser("compute", help="materialise attributes for archive months (YYYY-MM ...)")
    c.add_argument("archives", nargs="+")
    c.add_argument("--mode", choices=["pit", "latest"], default="pit")
    sub.add_parser("sql", help="print the compiled Spark SQL for the catalog")
    sub.add_parser("bench", help="parity, leakage, backtest, drift, lookup -> reports/bench.json")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8630)
    a = p.parse_args(argv)

    if a.cmd == "generate":
        from .generate import generate

        print(json.dumps(generate(a.consumers), indent=2))
    elif a.cmd == "load":
        from . import lake
        from .spark import session

        print(json.dumps(lake.load(session()), indent=2))
    elif a.cmd == "compute":
        from . import attributes, lake
        from .spark import session

        print(json.dumps(attributes.materialise(session(), [lake.month_index(x) for x in a.archives], (a.mode,)), indent=2))
    elif a.cmd == "sql":
        from . import compiler

        print(compiler.compile_sql(compiler.load()))
    elif a.cmd == "bench":
        from .bench import main as bench

        r = bench()
        print(json.dumps({k: r[k] for k in ("parity", "backtest")}, indent=2))
    elif a.cmd == "serve":
        import uvicorn

        uvicorn.run("credit_attrs.api:app", host="0.0.0.0", port=a.port)


if __name__ == "__main__":
    main()
