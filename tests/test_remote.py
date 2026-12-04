import h5py
import numpy as np
import pytest

from bhudrishti.data.remote import HTTPRangeFile, RangeRequestError


class FakeResponse:
    def __init__(self, status, content=b"", headers=None, url="https://signed.example/f.h5"):
        self.status_code = status
        self.content = content
        self.headers = headers or {}
        self.url = url


class FakeSession:
    """Serves byte ranges of an in-memory file, like a server that honours Range headers."""

    def __init__(self, data: bytes, status=206):
        self.data = data
        self.status = status
        self.requests = []

    def get(self, url, headers=None, allow_redirects=True):
        self.requests.append((url, headers["Range"]))
        if self.status != 206:
            return FakeResponse(self.status)
        start, end = (int(v) for v in headers["Range"].split("=")[1].split("-"))
        end = min(end, len(self.data) - 1)
        return FakeResponse(
            206,
            self.data[start : end + 1],
            {"Content-Range": f"bytes {start}-{end}/{len(self.data)}"},
        )


def test_read_seek_and_cache():
    data = bytes(range(256)) * 40
    f = HTTPRangeFile("https://x/f.bin", FakeSession(data), block_size=1000)
    assert f.size == len(data)
    f.seek(995)
    assert f.read(10) == data[995:1005]  # spans two blocks
    f.seek(-5, 2)
    assert f.read() == data[-5:]
    before = f.bytes_fetched
    f.seek(995)
    f.read(10)
    assert f.bytes_fetched == before  # served from cache
    assert f.url == "https://signed.example/f.h5"  # redirect target reused


def test_h5py_reads_subset_without_whole_file(tmp_path):
    path = tmp_path / "big.h5"
    with h5py.File(path, "w") as h:
        h.create_dataset(
            "phase",
            data=np.arange(1000 * 1000, dtype="float32").reshape(1000, 1000),
            chunks=(100, 100),
        )
    data = path.read_bytes()
    session = FakeSession(data)
    with h5py.File(HTTPRangeFile("https://x/big.h5", session, block_size=64 * 1024), "r") as h:
        window = h["phase"][100:200, 300:400]
    np.testing.assert_array_equal(window[0, :3], [100300, 100301, 100302])
    fetched = sum(1 for _ in session.requests)
    assert fetched < 20
    assert len(data) > 3_000_000


def test_errors_are_explained():
    with pytest.raises(RangeRequestError, match="HTTP 401"):
        HTTPRangeFile("https://x/f", FakeSession(b"abc", status=401))
