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

NISAR short-record workflow (reads only the study-area part of each GUNW over HTTP)::

    bhudrishti nisar-search kapashera                 # continuous 12-day chains, no login
    bhudrishti nisar-fetch kapashera                  # measures the first read, then asks
    bhudrishti nisar-run kapashera --checkpoint runs/sim/nisar_ft/best.pt

Infrastructure screening (stretches and hexagon neighbourhoods, never single buildings)::

    bhudrishti osm kapashera                          # railways and major roads (OSM, ODbL)
    bhudrishti risk kapashera --mintpy -d ascending -p 27
    bhudrishti risk kapashera --nisar results/kapashera/nisar_D034_F074_velocity.nc
    bhudrishti web-export                             # refresh web/data for the website and API

Context for interpretation (rainfall, total water storage, well levels)::

    bhudrishti context kapashera --start 2014-10-01   # GPM IMERG + GRACE-FO, asks before downloading
    bhudrishti wells kapashera data/context/cgwb_wells.csv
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


def _nisar_segment(args):
    from bhudrishti.pipeline.nisar import chain_segments, latest_window, search_by_maturity

    region = get_region(args.region)
    levels = ("VALIDATED", "PROVISIONAL") if not args.validated_only else ("VALIDATED",)
    segments = chain_segments(search_by_maturity(region, levels))
    if not segments:
        raise SystemExit(f"No NISAR GUNW products over {region.name}.")
    return region, segments, latest_window(segments[args.segment])


def _cmd_nisar_search(args) -> int:
    region, segments, chosen = _nisar_segment(args)
    print(f"Continuous NISAR GUNW chains over {region.name} (longest first):")
    for i, s in enumerate(segments[:10]):
        print(f"  [{i}] {s.describe()}")
    print(f"Selected [{args.segment}] -> model window: {chosen.describe()}")
    return 0


def _cmd_nisar_fetch(args) -> int:
    from bhudrishti.data.credentials import check_netrc
    from bhudrishti.data.remote import HTTPRangeFile, earthdata_session
    from bhudrishti.pipeline.nisar import fetch_subsets

    status = check_netrc()
    if not status.ready:
        print(status.message)
        return 1
    region, _, seg = _nisar_segment(args)
    whole = sum(r.bytes or 0 for r in seg.records) / 1e9
    print(f"{seg.describe()}\nWhole files would be {whole:.1f} GB; only the AOI window is read.")
    session = earthdata_session()
    fetched = []

    def open_remote(rec):
        fh = HTTPRangeFile(rec.url, session, block_size=1 << 20)
        fetched.append(fh)
        return fh

    fetch_subsets(
        region, type(seg)(seg.direction, seg.track, seg.frame, seg.records[:1]), open_remote
    )
    if fetched and len(seg.records) > 1 and not args.yes:
        est = fetched[0].bytes_fetched * (len(seg.records) - 1) / 1e6
        answer = input(
            f"First file needed {fetched[0].bytes_fetched / 1e6:.1f} MB. "
            f"Read the other {len(seg.records) - 1} (~{est:.0f} MB)? Type 'yes': "
        )
        if answer.strip().lower() != "yes":
            print("Stopped after the first file.")
            return 1
    fetch_subsets(region, seg, open_remote)
    total = sum(f.bytes_fetched for f in fetched) / 1e6
    print(f"Done: {len(seg.records)} subsets, {total:.0f} MB read in total.")
    return 0


def _cmd_nisar_run(args) -> int:
    from bhudrishti.data.dem import dem_on_grid
    from bhudrishti.pipeline.nisar import (
        estimate_velocity,
        load_stack,
        reference_velocity,
        save_velocity,
        subset_dir,
    )

    region, _, seg = _nisar_segment(args)
    folder = subset_dir(region, seg)
    paths = [folder / f"{Path(r.granule).stem}.nc" for r in seg.records]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        print(f"{len(missing)} subsets missing in {folder}; run nisar-fetch first.")
        return 1
    stack = load_stack(paths)
    dem = dem_on_grid(stack.x, stack.y, stack.crs)
    model = None
    if args.checkpoint:
        from bhudrishti.ml.train import load_checkpoint

        model, _ = load_checkpoint(args.checkpoint)
    ds = estimate_velocity(stack, dem, model=model, mc_samples=args.mc_samples)
    ds, text = reference_velocity(ds, region)
    print(text)
    print(f"Saved {save_velocity(ds, region, seg.tag)}")
    return 0


def _osm_lines(region):
    from bhudrishti.config import REPO_ROOT
    from bhudrishti.risk.osm import fetch_lines

    return fetch_lines(region.aoi, cache=REPO_ROOT / "data" / "osm" / f"{region.key}.json")


def _cmd_osm(args) -> int:
    region = get_region(args.region)
    lines = _osm_lines(region)
    km = lines.to_crs(lines.estimate_utm_crs()).length / 1000
    print(f"{len(lines)} OSM ways over {region.name} (c) OpenStreetMap contributors, ODbL")
    print(km.groupby([lines.asset, lines.subtype]).sum().round(1).to_string())
    return 0


def _cmd_risk(args) -> int:
    from bhudrishti.pipeline.risk import grid_from_mintpy, grid_from_nisar, run_risk
    from bhudrishti.pipeline.s1 import MINTPY_WORK, track_tag

    region = get_region(args.region)
    if args.nisar:
        grid = grid_from_nisar(Path(args.nisar), args.method)
        source = {"sensor": "NISAR", "file": Path(args.nisar).name, "method": args.method}
    elif args.mintpy:
        work = MINTPY_WORK / f"{region.key}_{track_tag(args.direction, args.path)}"
        grid = grid_from_mintpy(work)
        source = {"sensor": "Sentinel-1", "mintpy": work.name, "method": "MintPy SBAS"}
    else:
        print("Give --mintpy (with -d/-p) or --nisar FILE.")
        return 1
    stretches, hexes, out = run_risk(region, grid, _osm_lines(region), source)
    print(stretches.risk_class.value_counts().to_string())
    print(f"Wrote {out}")
    return 0


def _cmd_web_export(args) -> int:
    from bhudrishti.web_export import export_all

    export_all()
    return 0


def _cmd_context(args) -> int:
    import json
    from datetime import date

    from bhudrishti.config import REPO_ROOT
    from bhudrishti.context.cmr import search_granules
    from bhudrishti.context.grace import COLLECTION, trend_cm_per_year, tws_series
    from bhudrishti.context.rainfall import FINAL_MONTHLY, LATE_DAILY, monthly_rainfall
    from bhudrishti.data.credentials import check_netrc
    from bhudrishti.data.remote import HTTPRangeFile, earthdata_session

    region = get_region(args.region)
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end) if args.end else date.today()
    grace = search_granules(*COLLECTION, date(2002, 1, 1), end)
    n_final = len(search_granules(*FINAL_MONTHLY, start, min(end, date(2025, 9, 30)), region.aoi))
    n_late = len(search_granules(*LATE_DAILY, max(start, date(2025, 10, 1)), end, region.aoi))
    grace_mb = sum(g.size_mb or 0 for g in grace[-1:])
    print(
        f"GRACE-FO: 1 file, {grace_mb:.0f} MB (whole file). IMERG: {n_final} monthly + {n_late} "
        "daily files, read for the study area only (a few MB each, measured as it runs)."
    )
    status = check_netrc()
    if not status.ready:
        print(status.message)
        return 1
    if not args.yes and input("Type 'yes' to download: ").strip().lower() != "yes":
        print("Cancelled.")
        return 1
    session = earthdata_session()
    out = REPO_ROOT / "data" / "context" / region.key
    out.mkdir(parents=True, exist_ok=True)
    gfile = out / Path(grace[-1].url).name
    if not gfile.exists():
        resp = session.get(grace[-1].url, timeout=600)
        resp.raise_for_status()
        gfile.write_bytes(resp.content)
    series = tws_series(gfile, region.aoi)
    rain = monthly_rainfall(region.aoi, start, end, lambda url: HTTPRangeFile(url, session))
    summary = {
        "region": region.key,
        "grace_trend_cm_per_yr": round(trend_cm_per_year(series, start, end), 2),
        "grace_note": "total water storage over ~300 km mascons, not groundwater alone",
        "rainfall": [{**r, "month": r["month"].isoformat()} for r in rain],
        "grace": [{"date": d.isoformat(), "lwe_cm": round(v, 2)} for d, v in series],
    }
    path = REPO_ROOT / "results" / region.key / "context.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"GRACE trend {summary['grace_trend_cm_per_yr']} cm/yr; wrote {path}")
    return 0


def _cmd_wells(args) -> int:
    from bhudrishti.config import REPO_ROOT
    from bhudrishti.context.wells import load_wells, well_trends

    region = get_region(args.region)
    trends = well_trends(load_wells(args.csv), bbox=region.aoi)
    out = REPO_ROOT / "results" / region.key / "well_trends.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    trends.to_csv(out, index=False)
    print(f"{len(trends)} wells with >= 4 years of pre-monsoon readings; wrote {out}")
    if len(trends):
        print(f"Median water-table trend: {trends.water_table_trend_m_per_yr.median():+.2f} m/yr")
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

    def nisar_args(p):
        p.add_argument("region")
        p.add_argument(
            "--segment", type=int, default=0, help="index from nisar-search (0 = longest)"
        )
        p.add_argument("--validated-only", action="store_true")

    p = sub.add_parser("nisar-search", help="continuous NISAR GUNW chains (no login needed)")
    nisar_args(p)
    p.set_defaults(func=_cmd_nisar_search)

    p = sub.add_parser(
        "nisar-fetch", help="read the AOI window of each GUNW (asks after the first)"
    )
    nisar_args(p)
    p.add_argument("--yes", action="store_true")
    p.set_defaults(func=_cmd_nisar_fetch)

    p = sub.add_parser("nisar-run", help="model and baseline velocity from fetched NISAR subsets")
    nisar_args(p)
    p.add_argument("--checkpoint", help="U-Net checkpoint (trained on simulated data)")
    p.add_argument("--mc-samples", type=int, default=16)
    p.set_defaults(func=_cmd_nisar_run)

    p = sub.add_parser("osm", help="fetch railways and major roads from OpenStreetMap (cached)")
    p.add_argument("region")
    p.set_defaults(func=_cmd_osm)

    p = sub.add_parser("risk", help="rank stretches and hexagons from a velocity map")
    p.add_argument("region")
    p.add_argument("--mintpy", action="store_true", help="use the MintPy run of -d/-p")
    p.add_argument("-d", "--direction", choices=["ascending", "descending"])
    p.add_argument("-p", "--path", type=int)
    p.add_argument("--nisar", help="velocity file from nisar-run")
    p.add_argument("--method", choices=["model", "baseline"], default="model")
    p.set_defaults(func=_cmd_risk)

    sub.add_parser("web-export", help="write web/data for the website and API").set_defaults(
        func=_cmd_web_export
    )

    p = sub.add_parser("context", help="rainfall (GPM IMERG) and water storage (GRACE-FO)")
    p.add_argument("region")
    p.add_argument("--start", default="2014-10-01")
    p.add_argument("--end")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(func=_cmd_context)

    p = sub.add_parser("wells", help="water-table trends from a CGWB / India-WRIS CSV export")
    p.add_argument("region")
    p.add_argument("csv")
    p.set_defaults(func=_cmd_wells)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
