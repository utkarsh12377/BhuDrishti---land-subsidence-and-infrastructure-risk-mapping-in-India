"""Inference with uncertainty, on patches or whole scenes.

* **Aleatoric** uncertainty: the network's own predicted variance, averaged over samples.
* **Epistemic** uncertainty: spread of the mean across Monte-Carlo dropout samples.
* **Total** = sqrt(aleatoric^2 + epistemic^2).

Large scenes are cut into overlapping patches whose predictions are blended with smooth weights,
so there are no seams at patch edges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from bhudrishti.ml.unet import UNet, enable_mc_dropout


@dataclass
class Prediction:
    mean: np.ndarray  # cm/yr LOS
    aleatoric_std: np.ndarray
    epistemic_std: np.ndarray

    @property
    def total_std(self) -> np.ndarray:
        return np.sqrt(self.aleatoric_std**2 + self.epistemic_std**2)


@torch.no_grad()
def predict_patch(
    model: UNet, x: np.ndarray, mc_samples: int = 16, device: str = "cpu"
) -> Prediction:
    """x: (C, H, W). With mc_samples <= 1 dropout is off and epistemic std is zero."""
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None].to(device)
    model.to(device)
    if mc_samples > 1:
        enable_mc_dropout(model)
    else:
        model.eval()
    means, variances = [], []
    for _ in range(max(mc_samples, 1)):
        m, lv = model(xt)
        means.append(m[0].cpu().numpy())
        variances.append(torch.exp(lv[0]).cpu().numpy())
    means_a = np.stack(means)
    model.eval()
    return Prediction(
        mean=means_a.mean(axis=0),
        aleatoric_std=np.sqrt(np.stack(variances).mean(axis=0)),
        epistemic_std=means_a.std(axis=0) if mc_samples > 1 else np.zeros_like(means_a[0]),
    )


def _weights(size: int) -> np.ndarray:
    w = np.hanning(size + 2)[1:-1]
    return np.outer(w, w) + 1e-3


def predict_scene(
    model: UNet,
    x: np.ndarray,
    patch: int = 64,
    overlap: int = 16,
    mc_samples: int = 16,
    device: str = "cpu",
) -> Prediction:
    """Sliding-window prediction over a scene of any size (padded by reflection)."""
    C, H, W = x.shape
    step = patch - overlap
    ph = max(patch, int(np.ceil((H - overlap) / step)) * step + overlap)
    pw = max(patch, int(np.ceil((W - overlap) / step)) * step + overlap)
    xp = np.pad(x, ((0, 0), (0, ph - H), (0, pw - W)), mode="reflect")
    acc = {k: np.zeros((ph, pw)) for k in ("mean", "ale", "epi", "w")}
    w = _weights(patch)
    for r in range(0, ph - patch + 1, step):
        for c in range(0, pw - patch + 1, step):
            p = predict_patch(model, xp[:, r : r + patch, c : c + patch], mc_samples, device)
            sl = (slice(r, r + patch), slice(c, c + patch))
            acc["mean"][sl] += w * p.mean
            acc["ale"][sl] += w * p.aleatoric_std**2
            acc["epi"][sl] += w * p.epistemic_std**2
            acc["w"][sl] += w
    wsum = acc["w"][:H, :W]
    return Prediction(
        mean=acc["mean"][:H, :W] / wsum,
        aleatoric_std=np.sqrt(acc["ale"][:H, :W] / wsum),
        epistemic_std=np.sqrt(acc["epi"][:H, :W] / wsum),
    )
