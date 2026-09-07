"""BhuDrishti: land subsidence and infrastructure risk mapping in India.

The package is split by stage of the pipeline:

- ``bhudrishti.data``  - searching, ordering and downloading radar and context data
- ``bhudrishti.insar`` - interferometry helpers (masking, geometry, reference point, SBAS)
- ``bhudrishti.sim``   - simulator for sinking ground plus realistic radar noise
- ``bhudrishti.ml``    - U-Net that separates deformation from atmospheric noise
- ``bhudrishti.risk``  - ranking railway and road stretches by subsidence risk
- ``bhudrishti.api``   - FastAPI service behind the public website
"""

__version__ = "0.1.0"
