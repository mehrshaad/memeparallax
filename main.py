from __future__ import annotations

import argparse
import logging

from config import PATHS_MAP
from prism.cache import JsonlStore, read_jsonl
from prism.client import OpenRouterClient
from prism.dataset import Meme, build_index, load_index
from prism.runner import Runner, plan_jobs
from prism.settings import Config, load_config

logger = logging.getLogger(__name__)


def run_memes(cfg: Config) -> list[Meme]:
    memes = load_index(cfg.paths.index_csv, cfg.include_conflict)
    if cfg.paths.meme_ids is not None:
        ids = {r["meme_id"] for r in read_jsonl(cfg.paths.meme_ids)}
        memes = [m for m in memes if m.meme_id in ids]
        missing = len(ids) - len(memes)
        if missing:
            logger.warning("%d meme ids of %s are not in the index", missing, cfg.paths.meme_ids)
    return memes


def cmd_index(args: argparse.Namespace) -> int:
    build_index(args.root, args.out)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.run, args.set)
    jobs = plan_jobs(run_memes(cfg), cfg, conditions=args.conditions.split(",") if args.conditions else None)
    if args.limit is not None:
        jobs = jobs[:args.limit]
    client = None if args.dry_run else OpenRouterClient(cfg)
    summary = Runner(cfg, client, JsonlStore).run(jobs, dry_run=args.dry_run)
    print(summary)
    if args.dry_run:
        print(f"dry run: {sum(summary.counts.values())} calls to make, estimated ${summary.total_cost_usd:.2f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="main.py")
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index", help="build data/index/polimeme.csv from the PoliMeme folders")
    index.add_argument("--root", default=PATHS_MAP["polimeme_root"])
    index.add_argument("--out", default=PATHS_MAP["index_csv"])
    run = sub.add_parser("run", help="ask a model every (meme, condition) of a preset; answers are cached")
    run.add_argument("--run", required=True, help="preset name in config.RUN_PRESETS")
    run.add_argument("--set", action="append", default=[], help="override a config value, e.g. --set paths.index_csv=other.csv")
    run.add_argument("--conditions", default=None, help="comma list, a subset of the preset's conditions")
    run.add_argument("--limit", type=int, default=None, help="first N calls only (calls are ordered meme by meme)")
    run.add_argument("--dry-run", action="store_true", help="count the calls still to make and estimate the cost; no network")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    return {"index": cmd_index, "run": cmd_run}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
