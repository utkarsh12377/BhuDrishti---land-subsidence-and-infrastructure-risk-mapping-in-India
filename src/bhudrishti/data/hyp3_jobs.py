"""Order Sentinel-1 burst interferograms from ASF HyP3 and download them.

Safety rules built in:

* Nothing is submitted unless ``confirm=True`` is passed explicitly (the CLI asks first and prints
  the budget from ``bhudrishti.data.budget``).
* Submission stops if the account does not have enough credits left.
* Job names are neutral (region + track), because **every HyP3 job is publicly visible**.
* Credentials come only from ``.netrc``; this module never takes a password argument.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from bhudrishti.data.budget import credits_per_job
from bhudrishti.data.network import Network
from bhudrishti.data.s1_search import BurstStack

JOB_TYPE = "INSAR_ISCE_MULTI_BURST"
SUBMIT_CHUNK = 100


def batch_name(region_key: str, stack: BurstStack) -> str:
    """e.g. ``bhudrishti-kapashera-A027``; used to find the jobs again later."""
    return f"bhudrishti-{region_key}-{stack.direction[0]}{stack.path:03d}"


def _default_prepare() -> Callable[..., dict]:
    from hyp3_sdk import HyP3

    return HyP3.prepare_insar_isce_multi_burst_job


def prepare_jobs(
    region_key: str,
    stack: BurstStack,
    network: Network,
    looks: str = "20x4",
    apply_water_mask: bool = True,
    prepare: Callable[..., dict] | None = None,
) -> list[dict]:
    """One prepared multi-burst job per network pair. Nothing is sent to HyP3 here."""
    prepare = prepare or _default_prepare()
    name = batch_name(region_key, stack)
    jobs = []
    for ref_date, sec_date in network.pairs:
        if ref_date not in stack.granules or sec_date not in stack.granules:
            raise ValueError(f"Pair {ref_date}/{sec_date} uses a date missing from the stack")
        jobs.append(
            prepare(
                reference=list(stack.granules[ref_date]),
                secondary=list(stack.granules[sec_date]),
                name=name,
                apply_water_mask=apply_water_mask,
                looks=looks,
            )
        )
    return jobs


@dataclass
class SubmissionResult:
    submitted: int
    job_ids: list[str]
    credits_before: float | None
    credits_needed: int


class InsufficientCreditsError(RuntimeError):
    pass


def submit_jobs(
    prepared: Sequence[dict],
    n_bursts: int,
    looks: str,
    confirm: bool = False,
    hyp3=None,
    manifest: Path | None = None,
) -> SubmissionResult:
    """Submit prepared jobs after checking credits. Requires ``confirm=True``."""
    needed = credits_per_job(JOB_TYPE, looks, n_bursts) * len(prepared)
    if not confirm:
        raise PermissionError(
            f"Refusing to submit {len(prepared)} jobs ({needed} credits) without confirm=True"
        )
    if hyp3 is None:  # pragma: no cover - real service
        from hyp3_sdk import HyP3

        hyp3 = HyP3()  # reads ~/.netrc
    credits = hyp3.check_credits()
    if credits is not None and credits < needed:
        raise InsufficientCreditsError(f"Need {needed} credits but only {credits} remain")

    ids: list[str] = []
    for i in range(0, len(prepared), SUBMIT_CHUNK):
        batch = hyp3.submit_prepared_jobs(list(prepared[i : i + SUBMIT_CHUNK]))
        ids.extend(job.job_id for job in batch)

    result = SubmissionResult(len(ids), ids, credits, needed)
    if manifest:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return result


def download_batch(name: str, out_dir: Path, hyp3=None) -> list[Path]:
    """Download and unzip every finished, unexpired job with this name. Skips ones already here."""
    if hyp3 is None:  # pragma: no cover - real service
        from hyp3_sdk import HyP3

        hyp3 = HyP3()
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = hyp3.find_jobs(name=name)
    product_dirs = []
    for job in batch:
        if not job.succeeded() or job.expired():
            continue
        stem = Path(job.files[0]["filename"]).stem
        target = out_dir / stem
        if not target.is_dir():
            for zip_path in job.download_files(out_dir):
                unzip_product(Path(zip_path), out_dir)
                Path(zip_path).unlink()
        product_dirs.append(target)
    return product_dirs


def unzip_product(zip_path: Path, out_dir: Path) -> Path:
    """Extract a HyP3 zip safely (no absolute paths or '..' entries)."""
    out_dir = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            dest = (out_dir / member).resolve()
            if not dest.is_relative_to(out_dir):
                raise ValueError(f"Unsafe path in {zip_path.name}: {member}")
        zf.extractall(out_dir)
    return out_dir / zip_path.stem
