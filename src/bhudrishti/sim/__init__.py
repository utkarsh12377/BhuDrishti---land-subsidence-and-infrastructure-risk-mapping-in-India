"""Simulator: sinking ground plus realistic radar noise.

EVERYTHING PRODUCED HERE IS SYNTHETIC. Every output carries ``simulated=True`` in its metadata, and
``bhudrishti.sim.guard`` refuses to let simulated arrays be saved or published as real results.
"""

SIMULATED_FLAG = "simulated"
