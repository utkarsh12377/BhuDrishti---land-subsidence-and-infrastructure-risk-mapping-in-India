"""Check that NASA Earthdata credentials are available without ever reading them out.

asf_search, hyp3_sdk and requests all pick up credentials from a local ``.netrc`` file
(``_netrc`` also works on Windows). The file stays on your machine and is listed in
``.gitignore``. This module only answers "is there an entry for Earthdata?"; it never returns,
logs or prints the login or password.

Create the file yourself (do not paste the password anywhere else)::

    machine urs.earthdata.nasa.gov
        login <your Earthdata username>
        password <your Earthdata password>

On Linux/macOS also run ``chmod 600 ~/.netrc``.
"""

from __future__ import annotations

import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

EARTHDATA_HOST = "urs.earthdata.nasa.gov"


@dataclass(frozen=True)
class NetrcStatus:
    path: Path | None
    has_earthdata_entry: bool
    permissions_ok: bool
    message: str

    @property
    def ready(self) -> bool:
        return self.path is not None and self.has_earthdata_entry


def candidate_netrc_paths(home: Path | None = None) -> list[Path]:
    """Where requests/asf_search look for the file, in order."""
    if os.environ.get("NETRC"):
        return [Path(os.environ["NETRC"])]
    home = home or Path.home()
    return [home / ".netrc", home / "_netrc"]


def _has_machine_entry(text: str, host: str) -> bool:
    tokens = text.split()
    for i, tok in enumerate(tokens[:-1]):
        if tok == "machine" and tokens[i + 1] == host:
            return True
    return False


def check_netrc(home: Path | None = None, host: str = EARTHDATA_HOST) -> NetrcStatus:
    """Report whether a .netrc entry for ``host`` exists. Never exposes its contents."""
    for path in candidate_netrc_paths(home):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        has_entry = _has_machine_entry(text, host)
        del text  # do not keep the secret around longer than needed

        perms_ok = True
        if sys.platform != "win32":
            mode = stat.S_IMODE(path.stat().st_mode)
            perms_ok = (mode & 0o077) == 0
        if not has_entry:
            msg = f"{path} exists but has no 'machine {host}' entry."
        elif not perms_ok:
            msg = f"{path} is readable by other users; run: chmod 600 {path}"
        else:
            msg = f"Earthdata credentials found in {path}."
        return NetrcStatus(path, has_entry, perms_ok, msg)

    return NetrcStatus(
        None,
        False,
        False,
        "No .netrc found. Create ~/.netrc (or ~/_netrc on Windows) with a "
        f"'machine {host}' entry. See bhudrishti.data.credentials for the format.",
    )
