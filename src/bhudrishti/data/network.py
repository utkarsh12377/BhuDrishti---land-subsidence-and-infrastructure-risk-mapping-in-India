"""Choose which pairs of dates to turn into interferograms (the SBAS network).

Rules used here:

* Pair every date with its next ``n_neighbours`` dates, as long as they are within
  ``max_temporal_days``. Short pairs keep coherence high.
* Optionally add roughly one-year pairs. They are taken in the same season, so they decorrelate
  less over farmland than 6-month pairs, and they tie the network together across the monsoon,
  when short pairs often lose coherence.
* The network must be **connected** (one piece). A split network cannot be inverted into a single
  time series. If a data gap splits it, the shortest pair bridging the gap is added and reported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

Pair = tuple[date, date]


@dataclass
class Network:
    dates: list[date]
    pairs: list[Pair]
    bridges: list[Pair] = field(default_factory=list)

    @property
    def n_pairs(self) -> int:
        return len(self.pairs)

    def temporal_baselines(self) -> list[int]:
        return [(b - a).days for a, b in self.pairs]

    def degree(self) -> dict[date, int]:
        deg = dict.fromkeys(self.dates, 0)
        for a, b in self.pairs:
            deg[a] += 1
            deg[b] += 1
        return deg


def connected_components(dates: Sequence[date], pairs: Sequence[Pair]) -> list[list[date]]:
    """Union-find over the dates; returns components sorted by first date."""
    parent = {d: d for d in dates}

    def find(x: date) -> date:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[date, list[date]] = {}
    for d in dates:
        groups.setdefault(find(d), []).append(d)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def select_sbas_pairs(
    dates: Sequence[date],
    n_neighbours: int = 3,
    max_temporal_days: int = 60,
    annual: bool = True,
    annual_tolerance_days: int = 24,
) -> Network:
    """Build a connected small-baseline network over ``dates``."""
    if n_neighbours < 1:
        raise ValueError("n_neighbours must be at least 1")
    dates = sorted(set(dates))
    pairs: set[Pair] = set()

    for i, d in enumerate(dates):
        for later in dates[i + 1 : i + 1 + n_neighbours]:
            if (later - d).days <= max_temporal_days:
                pairs.add((d, later))

    if annual:
        for i, d in enumerate(dates):
            best = None
            for later in dates[i + 1 :]:
                gap = abs((later - d).days - 365)
                if gap <= annual_tolerance_days and (best is None or gap < best[0]):
                    best = (gap, later)
                if (later - d).days > 365 + annual_tolerance_days:
                    break
            if best:
                pairs.add((d, best[1]))

    bridges: list[Pair] = []
    components = connected_components(dates, sorted(pairs))
    while len(components) > 1:
        # Bridge the first two components with the shortest pair between them.
        a, b = components[0], components[1]
        bridge = min(((x, y) for x in a for y in b), key=lambda p: abs((p[1] - p[0]).days))
        bridge = tuple(sorted(bridge))
        pairs.add(bridge)
        bridges.append(bridge)
        components = connected_components(dates, sorted(pairs))

    return Network(dates=list(dates), pairs=sorted(pairs), bridges=bridges)
