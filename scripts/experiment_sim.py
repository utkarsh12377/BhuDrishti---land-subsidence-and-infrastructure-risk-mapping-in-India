"""SIMULATED experiment for the research question.

Question: can a model trained on simulated data recover sinking rates from only a few months of
NISAR-like data, and does it beat the classical baseline given the *same* input?

Steps
1. Train the U-Net on simulated Sentinel-1 stacks (2-6 month records).
2. Fine-tune it on simulated NISAR stacks (L-band noise, larger ionosphere).
3. Test on held-out simulated scenes (disjoint seeds = disjoint "regions"):
   - Sentinel-1, and NISAR with 5, 8, 11 and 15 dates (~2, 3, 4 and 6 months);
   - methods: classical baseline (SBAS + height correlation + line fit), S1 model zero-shot,
     NISAR fine-tuned model.
4. Write metrics (JSON + Markdown) and figures to ``results/simulated/``.

EVERY NUMBER AND FIGURE PRODUCED HERE COMES FROM SIMULATED DATA.

Run (CPU, ~30 min):  python scripts/experiment_sim.py
Bigger run on a Kaggle GPU:  python scripts/experiment_sim.py --n-train 8000 --epochs 30 ...
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bhudrishti.ml.baseline import baseline_velocity
from bhudrishti.ml.dataset import precompute_samples, seeds_for
from bhudrishti.ml.evaluate import pool_metrics
from bhudrishti.ml.infer import predict_patch
from bhudrishti.ml.train import TrainConfig, load_checkpoint, scene_config, train
from bhudrishti.sim.scene import nisar_config

BANNER = "SIMULATED DATA"
DEFORM_THRESHOLD = -1.0  # cm/yr LOS

# Static-figure colours (light surface), from the dataviz reference palette.
SERIES = {"baseline": "#257de0", "model_nisar_ft": "#f47230", "model_s1_zero_shot": "#00b894"}
LABELS = {
    "baseline": "Classical baseline",
    "model_nisar_ft": "U-Net, fine-tuned on NISAR sims",
    "model_s1_zero_shot": "U-Net, Sentinel-1 sims only",
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def evaluate(samples, models: dict, mc_samples: int) -> dict:
    per_method: dict[str, list] = {"baseline": [], **{k: [] for k in models}}
    for s in samples:
        v, std = baseline_velocity(s.x)
        per_method["baseline"].append((v, s.y, s.valid, std))
        for name, model in models.items():
            p = predict_patch(model, s.x, mc_samples=mc_samples)
            per_method[name].append((p.mean, s.y, s.valid, p.total_std))
    return {k: pool_metrics(v, DEFORM_THRESHOLD).as_dict() for k, v in per_method.items()}


def markdown_table(results: dict) -> str:
    rows = [
        f"# Simulated experiment results ({BANNER})",
        "",
        "All numbers below come from **simulated** stacks (`bhudrishti.sim`). They test the method,",
        "not any real place. Velocities are LOS, cm/yr. 'Deforming' = true rate below "
        f"{DEFORM_THRESHOLD} cm/yr. Coverage = share of pixels inside the 95% interval.",
        "",
        "| Test set | Method | RMSE | RMSE deforming | RMSE stable | Bias | F1 | 95% coverage |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for test_name, methods in results["tests"].items():
        for method, m in methods.items():
            rows.append(
                f"| {test_name} | {LABELS[method]} | {m['rmse']:.2f} | {m['rmse_deforming']:.2f} | "
                f"{m['rmse_stable']:.2f} | {m['bias']:+.2f} | {m['f1']:.2f} | {m['coverage_95']:.2f} |"
            )
    return "\n".join(rows) + "\n"


def plot_record_length(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lengths = results["nisar_lengths"]
    months = [round((n - 1) * 12 / 30.4, 1) for n in lengths]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    ends = []
    for method in ("baseline", "model_s1_zero_shot", "model_nisar_ft"):
        ys = [results["tests"][f"NISAR {n} dates"][method]["rmse_deforming"] for n in lengths]
        ax.plot(months, ys, color=SERIES[method], lw=2, marker="o", ms=6, label=LABELS[method])
        ends.append([ys[-1], ys[-1], method])
    # End-of-line value labels, nudged apart so close values do not overlap.
    ax.set_ylim(bottom=0)
    lo, hi = ax.get_ylim()
    gap = 0.05 * (hi - lo)
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + gap)
    for value, y_text, _method in ends:
        ax.annotate(
            f"{value:.2f}",
            (months[-1], value),
            xytext=(months[-1] + 0.12, y_text),
            textcoords="data",
            va="center",
            color=TEXT,
            fontsize=8,
        )
    ax.set_xlim(right=months[-1] + 0.6)
    ax.set_xlabel("Length of the NISAR-like record (months)", color=TEXT)
    ax.set_ylabel("RMSE on sinking pixels (cm/yr, LOS)", color=TEXT)
    ax.set_title(f"{BANNER}: error vs record length", color=TEXT, loc="left", fontsize=11)
    ax.grid(color=GRID, lw=0.8)
    ax.set_ylim(bottom=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=TEXT2)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def plot_example(sample, model, out: Path, mc_samples: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    diverging = LinearSegmentedColormap.from_list(
        "red_gray_blue", ["#8f1d1e", "#ec4647", "#efefef", "#338ced", "#0e3d7e"]
    )
    sequential = LinearSegmentedColormap.from_list(
        "blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    )
    diverging = diverging.with_extremes(bad="#9c9c9c")
    sequential = sequential.with_extremes(bad="#9c9c9c")
    base, _ = baseline_velocity(sample.x)
    pred = predict_patch(model, sample.x, mc_samples=mc_samples)
    mask = ~sample.valid
    panels = [
        ("True rate", sample.y),
        ("Classical baseline", base),
        ("U-Net (NISAR fine-tuned)", pred.mean),
    ]
    lim = max(2.0, float(np.nanmax(np.abs(sample.y))))
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.2), dpi=150, layout="constrained")
    for ax, (title, arr) in zip(axes[:3], panels, strict=True):
        im = ax.imshow(np.ma.masked_where(mask, arr), cmap=diverging, vmin=-lim, vmax=lim)
        ax.set_title(title, color=TEXT, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(
        im,
        ax=list(axes[:3]),
        location="bottom",
        shrink=0.5,
        aspect=40,
        label="LOS velocity, cm/yr (red = sinking)",
    )
    im2 = axes[3].imshow(np.ma.masked_where(mask, pred.total_std), cmap=sequential, vmin=0)
    axes[3].set_title("U-Net uncertainty (1 sigma)", color=TEXT, fontsize=10)
    axes[3].set_xticks([])
    axes[3].set_yticks([])
    fig.colorbar(im2, ax=axes[3], location="bottom", shrink=0.9, aspect=20, label="cm/yr")
    fig.suptitle(
        f"{BANNER} - one held-out NISAR-like test scene (~6 months, 80 m pixels); "
        "grey = low coherence (masked)",
        color=TEXT,
        fontsize=10,
        x=0.01,
        y=1.06,
        ha="left",
    )
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--n-train", type=int, default=1500)
    p.add_argument("--n-val", type=int, default=150)
    p.add_argument("--n-test", type=int, default=150)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--ft-train", type=int, default=800)
    p.add_argument("--ft-epochs", type=int, default=6)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--mc-samples", type=int, default=8)
    p.add_argument("--runs", default="runs/sim")
    p.add_argument("--out", default="results/simulated")
    p.add_argument(
        "--fresh", action="store_true", help="new training scenes every epoch (GPU runs)"
    )
    p.add_argument("--workers", type=int, default=0, help="DataLoader workers (with --fresh)")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    s1_cfg = TrainConfig(
        sensor="sentinel1",
        out=f"{args.runs}/s1",
        n_train=args.n_train,
        n_val=args.n_val,
        epochs=args.epochs,
        base=args.base,
        cache=0 if args.fresh else 1,
        fresh=int(args.fresh),
        num_workers=args.workers,
        device=args.device,
        processes=args.processes,
    )
    train(s1_cfg)
    ft_cfg = TrainConfig(
        sensor="nisar",
        out=f"{args.runs}/nisar_ft",
        n_train=args.ft_train,
        n_val=args.n_val,
        epochs=args.ft_epochs,
        base=args.base,
        lr=3e-4,
        init=f"{args.runs}/s1/best.pt",
        cache=0 if args.fresh else 1,
        fresh=int(args.fresh),
        num_workers=args.workers,
        device=args.device,
        processes=args.processes,
        seed_offset=100_000,
    )
    train(ft_cfg)

    s1_model, _ = load_checkpoint(f"{args.runs}/s1/best.pt")
    ft_model, _ = load_checkpoint(f"{args.runs}/nisar_ft/best.pt")
    models = {"model_s1_zero_shot": s1_model, "model_nisar_ft": ft_model}

    tests = {}
    s1_test = precompute_samples(
        scene_config("sentinel1", 64, 16), seeds_for("test", args.n_test), 16, args.processes
    )
    tests["Sentinel-1 2-6 months"] = evaluate(s1_test, models, args.mc_samples)
    lengths = [5, 8, 11, 15]
    nisar_examples = None
    for n in lengths:
        cfg = nisar_config(grid=(64, 64), n_dates=n)
        samples = precompute_samples(
            cfg, seeds_for("test", args.n_test, 500_000), 16, args.processes
        )
        tests[f"NISAR {n} dates"] = evaluate(samples, models, args.mc_samples)
        if n == lengths[-1]:
            nisar_examples = samples

    results = {
        "WARNING": "SIMULATED DATA - these metrics describe performance on synthetic stacks only",
        "deform_threshold_cm_yr": DEFORM_THRESHOLD,
        "nisar_lengths": lengths,
        "config": {k: v for k, v in vars(args).items()},
        "tests": tests,
        "runtime_minutes": round((time.time() - t0) / 60, 1),
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (out / "metrics.md").write_text(markdown_table(results), encoding="utf-8")
    plot_record_length(results, out / "rmse_vs_record_length.png")
    example = max(nisar_examples, key=lambda s: float(-s.y.min()) * (s.valid.mean() > 0.6))
    plot_example(example, ft_model, out / "example_nisar_scene.png", args.mc_samples)
    print(markdown_table(results))
    print(f"Done in {results['runtime_minutes']} min. Outputs in {out}")


if __name__ == "__main__":
    main()
