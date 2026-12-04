"""Read part of a remote file over HTTP range requests, so h5py can open a 2.4 GB NISAR GUNW and
fetch only the chunks that cover the study area.

Authentication: ``earthdata_session()`` builds an ``asf_search.ASFSession`` from the ``.netrc``
entry. Credentials are read from the local file and sent only to NASA Earthdata Login; they are
never printed, logged or returned.
"""

from __future__ import annotations

import io
import re
from collections import OrderedDict

_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")


class RangeRequestError(IOError):
    pass


class HTTPRangeFile(io.RawIOBase):
    """Seekable, read-only file over HTTP with an LRU block cache.

    ``session`` needs a requests-style ``get(url, headers=..., allow_redirects=True)``.
    ``bytes_fetched`` reports how much was actually downloaded.
    """

    def __init__(
        self,
        url: str,
        session,
        block_size: int = 1 << 22,
        max_blocks: int = 64,
        name: str | None = None,
    ) -> None:
        super().__init__()
        self.session = session
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.name = name or url.rsplit("/", 1)[-1]
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._pos = 0
        self.bytes_fetched = 0
        resp = self._get(url, 0, 0)
        self.url = getattr(resp, "url", url) or url  # follow redirects once (signed URL)
        total = _CONTENT_RANGE.match(resp.headers.get("Content-Range", ""))
        if not total or total.group(3) == "*":
            raise RangeRequestError(f"Server did not report a size for {self.name}")
        self.size = int(total.group(3))

    def _get(self, url: str, start: int, end: int):
        resp = self.session.get(
            url, headers={"Range": f"bytes={start}-{end}"}, allow_redirects=True
        )
        if resp.status_code != 206:
            raise RangeRequestError(
                f"Range request for {self.name} returned HTTP {resp.status_code}; "
                "is the Earthdata login (.netrc) set up?"
            )
        self.bytes_fetched += len(resp.content)
        return resp

    def _block(self, index: int) -> bytes:
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        start = index * self.block_size
        end = min(start + self.block_size, self.size) - 1
        data = self._get(self.url, start, end).content
        self._cache[index] = data
        if len(self._cache) > self.max_blocks:
            self._cache.popitem(last=False)
        return data

    # io.RawIOBase interface -------------------------------------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, buffer) -> int:
        view = memoryview(buffer).cast("B")
        want = min(len(view), max(self.size - self._pos, 0))
        done = 0
        while done < want:
            index, offset = divmod(self._pos + done, self.block_size)
            block = self._block(index)
            chunk = block[offset : offset + want - done]
            view[done : done + len(chunk)] = chunk
            done += len(chunk)
        self._pos += done
        return done


def earthdata_session():  # pragma: no cover - needs network and credentials
    """ASFSession authenticated from the local .netrc (credentials never leave this function)."""
    import netrc

    from asf_search import ASFSession

    from bhudrishti.data.credentials import EARTHDATA_HOST, check_netrc

    status = check_netrc()
    if not status.ready:
        raise PermissionError(status.message)
    login, _, password = netrc.netrc(str(status.path)).authenticators(EARTHDATA_HOST)
    session = ASFSession()
    session.auth_with_creds(login, password)
    del login, password
    return session
