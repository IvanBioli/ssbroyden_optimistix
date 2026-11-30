"""Download files from the LDNet data set on Zenodo without the whole archive.

The data of Regazzoni et al. (2024) is a single 7.6 GB zip file on Zenodo
(doi:10.5281/zenodo.10436827, CC-BY-4.0). Zip files keep their table of contents at
the end, so one member can be read with a few HTTP range requests; this module does
that with the standard library only, and checks the SHA-256 of the result.
"""

import hashlib
import io
import os
import pickle
import time
import urllib.error
import urllib.request
import zipfile

URL = "https://zenodo.org/records/10436827/files/data.zip?download=1"
HEADERS = {"User-Agent": "ssbroyden-optimistix-examples"}


def _urlopen(req, tries=8):
    """urlopen with retries on rate limiting (429) and server errors."""
    for k in range(tries):
        try:
            return urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or k == tries - 1:
                raise
            wait = float(e.headers.get("Retry-After") or 0) or min(2.0**k * 5, 300)
            time.sleep(wait)


class _HTTPRangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD", headers=HEADERS)
        with _urlopen(req) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        headers = dict(HEADERS, Range=f"bytes={self.pos}-{end}")
        with _urlopen(urllib.request.Request(self.url, headers=headers)) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def list_members(url=URL):
    with zipfile.ZipFile(io.BufferedReader(_HTTPRangeFile(url), 1 << 20)) as z:
        return [(i.filename, i.file_size) for i in z.infolist()]


def _sha256(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            sha.update(chunk)
    return sha.hexdigest()


def fetch_many(members, dest_dir, url=URL):
    """Save the `members` of the Zenodo archive under `dest_dir` (keeping their paths;
    existing files are skipped) and return ``{member: sha256}``. The archive is opened
    once and the members are read in archive order through a 64 MB buffer, so that
    neighbouring members cost one range request; zipfile checks each CRC-32."""
    todo = [m for m in members if not os.path.exists(os.path.join(dest_dir, m))]
    if todo:
        with zipfile.ZipFile(io.BufferedReader(_HTTPRangeFile(url), 1 << 26)) as z:
            infos = sorted((z.getinfo(m) for m in todo), key=lambda i: i.header_offset)
            for info in infos:
                dest = os.path.join(dest_dir, info.filename)
                os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
                with z.open(info) as src, open(dest + ".part", "wb") as out:
                    while chunk := src.read(1 << 22):
                        out.write(chunk)
                os.replace(dest + ".part", dest)
    return {m: _sha256(os.path.join(dest_dir, m)) for m in members}


def fetch(member, dest, sha256=None, url=URL):
    """Save `member` of the Zenodo archive to `dest` (skipped if already there) and
    return ``(dest, sha256)``; zipfile checks the CRC-32 of the member while reading."""
    if not os.path.exists(dest):
        os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
        with zipfile.ZipFile(io.BufferedReader(_HTTPRangeFile(url), 1 << 22)) as z:
            with z.open(member) as src, open(dest + ".part", "wb") as out:
                while chunk := src.read(1 << 22):
                    out.write(chunk)
        os.replace(dest + ".part", dest)
    h = _sha256(dest)
    if sha256 is not None and h != sha256:
        raise RuntimeError(f"checksum mismatch for {dest}: {h}")
    return dest, h


_NUMPY_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("collections", "OrderedDict"),
}


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Unpickler that builds only NumPy arrays, dtypes, scalars and plain containers."""

    def find_class(self, module, name):
        if (module, name) in _NUMPY_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused to load {module}.{name}")


def load_npy_dict(path):
    """Load a ``.npy`` file holding a pickled dict of arrays (the format of the LDNet data)
    without ``allow_pickle``: the pickle may only reference NumPy array types."""
    import numpy as np

    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                       else np.lib.format.read_array_header_2_0)
        dtype = read_header(f)[2]
        if not dtype.hasobject:
            f.seek(0)
            return np.load(f)
        obj = _NumpyOnlyUnpickler(f).load()
    return obj[()] if getattr(obj, "shape", None) == () else obj
