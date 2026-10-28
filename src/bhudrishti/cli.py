"""Command-line interface: ``bhudrishti <command> --help`` for details.

Sentinel-1 workflow for one track::

    bhudrishti check-auth
    bhudrishti search kapashera                       # tracks, dates, gaps
    bhudrishti plan kapashera -d ascending -p 27      # network + credits + download size
    bhudrishti submit data/work/kapashera/A027/plan.json   # asks before spending credits
    bhudrishti download kapashera -d ascending -p 27
    bhudrishti prepare-mintpy kapashera -d ascending -p 27
    smallbaselineApp.py mintpy_work/kapashera_A027/kapashera_A027.cfg --work-dir mintpy_work/kapashera_A027
    bhudrishti compare kapashera -d ascending -p 27
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bhudrishti.config import get_region


def _cmd_check_auth(args) -> int:
    from bhudrishti.data.credentials import check_netrc

    status = check_netrc()
    print(status.message)
    return 0 if status.ready else 1


def _cmd_search(args) -> int:
    from bhudrishti.data.s1_search import search_bursts, search_slc, summarise_tracks

    region = get_region(args.region)
    records = search_bursts(region) if args.bursts else search_slc(region)
    print(f"{len(records)} {'bursts' if args.bursts else 'SLC scenes'} over {region.name}")
    for s in summarise_tracks(records):
        print("  " + s.describe())
    return 0


def _cmd_plan(args) -> int:
    from bhudrishti.pipeline.s1 import make_plan, plan_path, save_plan

    region = get_region(args.region)
    stack, net, budget = make_plan(
        region,
        args.direction,
        args.path,
        n_neighbours=args.neighbours,
        max_temporal_days=args.max_days,
        annual=not args.no_annual,
        looks=args.looks,
    )
    print(f"Bursts: {', '.join(stack.burst_ids)}")
    print(
        f"Dates : {len(stack.dates)} ({stack.dates[0]} .. {stack.dates[-1]}), "
        f"{len(stack.dropped_dates)} dropped for missing bursts"
    )
    print(f"Pairs : {net.n_pairs} ({len(net.bridges)} bridging data gaps)")
    print(budget.report())
    file = save_plan(plan_path(region, args.direction, args.path), region, stack, net, budget)
    print(f"Plan saved to {file}. Nothing has been submitted.")
    return 0


def _cmd_submit(args) -> int:
    from bhudrishti.config import get_region as _get
    from bhudrishti.data.credentials import check_netrc
    from bhudrishti.data.hyp3_jobs import prepare_jobs, submit_jobs
    from bhudrishti.pipeline.s1 import load_plan

    status = check_netrc()
    if not status.ready:
        print(status.message)
        return 1
    region_key, stack, net, budget = load_plan(Path(args.plan))
    from bhudrishti.data.budget import credits_per_job

    all_jobs = prepare_jobs(region_key, stack, net, looks=budget["looks"])
    end = len(all_jobs) if args.limit is None else min(args.skip + args.limit, len(all_jobs))
    jobs = all_jobs[args.skip : end]
    if not jobs:
        print("No jobs in the selected range.")
        return 1
    credits = credits_per_job("INSAR_ISCE_MULTI_BURST", budget["looks"], len(stack.burst_ids))
    gb = budget["product_mb"] * len(jobs) / 1000
    print(
        f"About to submit pairs {args.skip}..{end - 1} of {len(all_jobs)}: {len(jobs)} HyP3 jobs "
        f"costing {credits * len(jobs)} credits (~{gb:.1f} GB to download, links expire after "
        "14 days)."
    )
    if not args.yes:
        answer = input("Type 'yes' to submit: ").strip().lower()
        if answer != "yes":
            print("Cancelled. Nothing submitted.")
            return 1
    manifest = Path(args.plan).with_name(f"submitted_{args.skip}_{end - 1}.json")
    res = submit_jobs(
        jobs, n_bursts=len(stack.burst_ids), looks=budget["looks"], confirm=True, manifest=manifest
    )
    print(f"Submitted {res.submitted} jobs for {_get(region_key).name}. Job IDs in {manifest}")
    return 0


def _cmd_download(args) -> int:
    from bhudrishti.data.hyp3_jobs import batch_name, download_batch
    from bhudrishti.data.s1_search import BurstStack
    from bhudrishti.pipeline.s1 import DATA, track_tag

    region = get_region(args.region)
    stack = BurstStack(args.direction.upper(), args.path, ())
    out = DATA / "hyp3" / region.key / track_tag(args.direction, args.path)
    dirs = download_batch(batch_name(region.key, stack), out)
    print(f"{len(dirs)} products in {out}")
    return 0


def _cmd_prepare_mintpy(args) -> int:
    from bhudrishti.pipeline.s1 import prepare_mintpy

    cfg, choice = prepare_mintpy(get_region(args.region), args.direction, args.path, args.tropo)
    print(choice.explain())
    print(f"MintPy config written to {cfg}")
    return 0


def _cmd_compare(args) -> int:
    from bhudrishti.pipeline.s1 import compare_run

    summary = compare_run(get_region(args.region), args.direction, args.path)
    if "benchmark" in summary:
        print(summary["benchmark"]["report"])
    print(
        f"Bowl median vertical: {summary['bowl_median_vertical_cm_yr']} cm/yr; "
        f"stable-area offset: {summary['stable_area_offset_cm_yr']} cm/yr"
    )
    return 0


def _track_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("region")
    p.add_argument("-d", "--direction", required=True, choices=["ascending", "descending"])
    p.add_argument("-p", "--path", required=True, type=int, help="relative orbit (track)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bhudrishti", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check-auth", help="is a .netrc Earthdata entry present?").set_defaults(
        func=_cmd_check_auth
    )

    p = sub.add_parser("search", help="summarise Sentinel-1 coverage (no login needed)")
    p.add_argument("region")
    p.add_argument("--bursts", action="store_true", help="search bursts instead of SLC scenes")
    p.set_defaults(func=_cmd_search)

    p = sub.add_parser("plan", help="build network and estimate credits; submits nothing")
    _track_args(p)
    p.add_argument("--neighbours", type=int, default=3)
    p.add_argument("--max-days", type=int, default=60)
    p.add_argument("--no-annual", action="store_true")
    p.add_argument("--looks", default="20x4", choices=["20x4", "10x2", "5x1"])
    p.set_defaults(func=_cmd_plan)

    p = sub.add_parser("submit", help="submit a saved plan to HyP3 (asks first)")
    p.add_argument("plan")
    p.add_argument("--skip", type=int, default=0, help="skip the first N pairs of the plan")
    p.add_argument("--limit", type=int, help="submit at most N pairs (e.g. 10 for a pilot)")
    p.add_argument("--yes", action="store_true", help="skip the interactive confirmation")
    p.set_defaults(func=_cmd_submit)

    p = sub.add_parser("download", help="download finished HyP3 products")
    _track_args(p)
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("prepare-mintpy", help="clip products, pick reference, write MintPy config")
    _track_args(p)
    p.add_argument(
        "--tropo",
        default="height_correlation",
        choices=["height_correlation", "pyaps", "gacos", "no"],
    )
    p.set_defaults(func=_cmd_prepare_mintpy)

    p = sub.add_parser("compare", help="sign check and benchmark comparison of a MintPy run")
    _track_args(p)
    p.set_defaults(func=_cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
