"""Keep simulated data from being mistaken for real results.

Any object with ``simulated`` set (``SimulatedStack``, an xarray object with the attribute, a dict
with the key) is treated as synthetic. Exporters for real-region results call ``require_real``.
"""

from __future__ import annotations

from bhudrishti.sim import SIMULATED_FLAG

BANNER = "SIMULATED DATA - not a measurement of any real place"


class SimulatedDataError(RuntimeError):
    pass


def is_simulated(obj) -> bool:
    if getattr(obj, "simulated", False) is True:
        return True
    attrs = getattr(obj, "attrs", None)
    if isinstance(attrs, dict) and attrs.get(SIMULATED_FLAG):
        return True
    if isinstance(obj, dict):
        if obj.get(SIMULATED_FLAG):
            return True
        props = obj.get("properties")
        if isinstance(props, dict) and props.get(SIMULATED_FLAG):
            return True
    return False


def require_real(obj, what: str = "this result") -> None:
    if is_simulated(obj):
        raise SimulatedDataError(f"Refusing to treat simulated data as {what}. {BANNER}")
