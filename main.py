#!/usr/bin/env python3
"""Entry point: serve five models on one (simulated) GPU.

Commands
    demo      run the five-stage insurance-claim pipeline end to end (default)
    compare   dedicated GPUs vs shared GPU vs bundle split, plus batching policies
    serve     start the HTTP serving layer on port 8080 (health: /readyz)
    catalog   list the model catalog with each model's serving configuration

Offline by default: everything runs in-process against a simulated GPU.
Point the demo at a running server with --url http://localhost:8080 (or set
MMSERVE_URL) to exercise the same pipeline over HTTP.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

from mmserve.catalog import CATALOG, total_footprint_gb
from mmserve.client import EngineClient
from mmserve.comparison import run_comparison
from mmserve.pipeline import run_claim_review
from mmserve.server import serve


def cmd_demo(args: argparse.Namespace) -> None:
    client = EngineClient(base_url=args.url, gpu_mem_gb=args.gpu_mem)
    run_claim_review(client, Path(args.data_dir), artifacts_dir=ROOT / "artifacts")


def cmd_compare(args: argparse.Namespace) -> None:
    run_comparison(
        n_claims=args.claims,
        seed=args.seed,
        gpu_mem_gb=args.gpu_mem or 12.0,
        wave_size=args.wave,
        price_per_gpu_hr=args.price,
    )


def cmd_serve(args: argparse.Namespace) -> None:
    serve(port=args.port, gpu_mem_gb=args.gpu_mem)


def cmd_catalog(_args: argparse.Namespace) -> None:
    print(f"{'alias':<15}{'primitive':<10}{'family':<20}{'mem':>7}{'cold':>7}  unit cost")
    print("-" * 76)
    for cfg in CATALOG.values():
        print(
            f"{cfg.alias:<15}{cfg.primitive:<10}{cfg.family:<20}"
            f"{cfg.mem_gb:>5.1f}GB{cfg.cold_load_s:>6.1f}s  "
            f"{cfg.unit_cost_ms:g} ms/{cfg.unit}"
        )
    print("-" * 76)
    print(f"total footprint if all resident: {total_footprint_gb():.1f} GB "
          "(fits a 24 GB L4; a 12 GB card forces LRU swaps)")
    print("upstream ids: " + ", ".join(c.model_id for c in CATALOG.values()))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    p_demo = sub.add_parser("demo", help="run the claim-review pipeline (default)")
    p_demo.add_argument("--gpu-mem", type=float, default=None,
                        help="simulated GPU memory in GB (default: MMSERVE_GPU_MEM_GB or 12)")
    p_demo.add_argument("--url", default=None,
                        help="engine URL, e.g. http://localhost:8080 (default: offline in-process)")
    p_demo.add_argument("--data-dir", default=str(ROOT / "data"))

    p_cmp = sub.add_parser("compare", help="placement + batching comparison")
    p_cmp.add_argument("--claims", type=int, default=40)
    p_cmp.add_argument("--seed", type=int, default=7)
    p_cmp.add_argument("--gpu-mem", type=float, default=12.0)
    p_cmp.add_argument("--wave", type=int, default=8)
    p_cmp.add_argument("--price", type=float, default=0.80, help="USD per GPU-hour")

    p_srv = sub.add_parser("serve", help="start the HTTP serving layer")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--gpu-mem", type=float, default=None)

    sub.add_parser("catalog", help="show the model catalog")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    command = args.command or "demo"
    if command == "demo" and args.command is None:
        args = build_parser().parse_args(["demo"])
    {"demo": cmd_demo, "compare": cmd_compare, "serve": cmd_serve, "catalog": cmd_catalog}[command](args)


if __name__ == "__main__":
    main(sys.argv[1:])
