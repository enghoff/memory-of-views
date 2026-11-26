"""Read members of a zip archive on Hugging Face by HTTP range requests (no full download).

    python -I remote_zip.py list scans/scene_00000_00.zip
    python -I remote_zip.py get scans/scene_00000_00.zip MEMBER OUTFILE
"""
import io
import os
import sys
import zipfile

import requests

REPO = "3dlg-hcvc/MultiScan"
# The dataset's commit every read is pinned to (Codex's design review, point 8): its main on 21 November 2026, last
# changed 2025-08-07, so every earlier read of the pilot (from main, 21 November) read this commit too.
REVISION = "c62c9aad850a8638ac3e42605926a65707600125"
UA = {"User-Agent": "perception-research-client/1.0"}
TOKEN: str | None = None     # a caller that holds the token another way may set it here; it wins over the rest


def token() -> str:
    """The Hugging Face read token MultiScan's gated repository needs (its terms accepted on the account): the one a
    caller set in TOKEN, else $HF_TOKEN, else the login huggingface_hub saved (`huggingface-cli login`)."""
    tok = (TOKEN or os.environ.get("HF_TOKEN") or "").strip()
    if not tok:
        try:
            from huggingface_hub import get_token
            tok = (get_token() or "").strip()
        except ImportError:
            tok = ""
    if not tok:
        raise RuntimeError("no Hugging Face token for MultiScan: set HF_TOKEN or run `huggingface-cli login` with an "
                           "account that has accepted the dataset's terms")
    return tok


def resolve(path: str) -> str:
    """The signed CDN address of one archive at REVISION (valid about an hour); needs the token, so it runs only on
    a machine that holds it (`token`)."""
    tok = token()
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path}"
    r = requests.head(url, headers={**UA, "Authorization": f"Bearer {tok}"}, allow_redirects=False, timeout=60)
    if r.status_code not in (301, 302, 303, 307, 308):
        r.raise_for_status()
        raise RuntimeError(f"no redirect for {path} (HTTP {r.status_code})")
    return r.headers["Location"]


def signed(path: str) -> str | None:
    """A signed address for `path` from the file MS_URLS names (a rented machine holds no key: the driver resolves
    the addresses where the token is and refreshes that file), or None where MS_URLS is unset."""
    import json
    m = os.environ.get("MS_URLS")
    if not m:
        return None
    return json.load(open(m))[path]


class RangeFile(io.RawIOBase):
    """A seekable read-only file over HTTP Range requests, resolving the redirect once (again when it lapses)."""

    def __init__(self, path: str, block: int = 1 << 20):
        self.path = path
        self.url = signed(path)
        if self.url is not None:
            self.hdr = dict(UA)
            h = requests.get(self.url, headers={**self.hdr, "Range": "bytes=0-0"}, timeout=60)
            if h.status_code != 206:
                h.raise_for_status()
            self.size = int(h.headers["Content-Range"].split("/")[-1])
        else:
            tok = token()
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path}"
            r = requests.head(url, headers={**UA, "Authorization": f"Bearer {tok}"}, allow_redirects=False, timeout=60)
            if r.status_code in (301, 302, 303, 307, 308):
                self.url, self.hdr = r.headers["Location"], dict(UA)     # a signed CDN address: no token sent there
                h = requests.head(self.url, headers=self.hdr, timeout=60)
            else:
                self.url, self.hdr = url, {**UA, "Authorization": f"Bearer {tok}"}
                h = r
            h.raise_for_status()
            self.size = int(h.headers["Content-Length"])
        self.pos, self.block, self.cache = 0, block, {}
        self.fetched = 0

    def _renew(self) -> None:
        """A lapsed signed address replaced: from MS_URLS's file (its driver refreshes it), or resolved afresh."""
        import time
        for _ in range(40):
            u = signed(self.path) if os.environ.get("MS_URLS") else resolve(self.path)
            if u != self.url:
                self.url = u
                return
            time.sleep(30)
        raise RuntimeError(f"no fresh signed address for {self.path}")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _get(self, a: int, b: int) -> bytes:
        for k in range(5):
            try:
                r = requests.get(self.url, headers={**self.hdr, "Range": f"bytes={a}-{b - 1}"}, timeout=300)
                if r.status_code == 206 and len(r.content) == b - a:
                    self.fetched += len(r.content)
                    return r.content
                if r.status_code == 403 and "Authorization" not in self.hdr:     # the signed address lapsed
                    self._renew()
                    continue
                if k == 4:
                    raise RuntimeError(f"HTTP {r.status_code}, {len(r.content)} of {b - a} bytes")
            except requests.RequestException:
                if k == 4:
                    raise
        raise RuntimeError("unreachable")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if n > 4 * self.block:                         # a large member: one request, uncached
            data = self._get(self.pos, self.pos + n)
        else:
            out = []
            a, b = self.pos, self.pos + n
            for blk in range(a // self.block, (b - 1) // self.block + 1):
                if blk not in self.cache:
                    s = blk * self.block
                    self.cache[blk] = self._get(s, min(self.size, s + self.block))
                    if len(self.cache) > 64:
                        self.cache.pop(next(iter(self.cache)))
                d = self.cache[blk]
                lo = max(a, blk * self.block) - blk * self.block
                hi = min(b, (blk + 1) * self.block) - blk * self.block
                out.append(d[lo:hi])
            data = b"".join(out)
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def fetch_member(zf: zipfile.ZipFile, rf: RangeFile, name: str, dst, part: int = 16 << 20, workers: int = 8):
    """Copy one member's decompressed bytes to the open binary file dst, its compressed bytes fetched by parallel
    range requests (the archive's members are deflated, so a member is read whole and in order)."""
    import struct
    import zlib
    from concurrent.futures import ThreadPoolExecutor
    zi = zf.getinfo(name)
    head = rf._get(zi.header_offset, zi.header_offset + 30)
    n_name, n_extra = struct.unpack("<HH", head[26:30])
    start = zi.header_offset + 30 + n_name + n_extra
    end = start + zi.compress_size
    spans = [(a, min(end, a + part)) for a in range(start, end, part)]
    d = zlib.decompressobj(-zlib.MAX_WBITS) if zi.compress_type == zipfile.ZIP_DEFLATED else None
    crc = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(rf._get, a, b) for a, b in spans[:workers * 2]]
        k = len(futs)
        for i in range(len(spans)):
            b = futs[i].result()
            futs[i] = None
            if k < len(spans):
                futs.append(ex.submit(rf._get, *spans[k]))
                k += 1
            out = d.decompress(b) if d else b
            crc = zlib.crc32(out, crc)
            dst.write(out)
    if d:
        out = d.flush()
        crc = zlib.crc32(out, crc)
        dst.write(out)
    if crc != zi.CRC:
        raise RuntimeError(f"CRC mismatch for {name}")
    return zi.file_size


def open_zip(path: str):
    f = RangeFile(path)
    return zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16)), f


if __name__ == "__main__":
    cmd, path = sys.argv[1], sys.argv[2]
    z, f = open_zip(path)
    if cmd == "list":
        for i in z.infolist():
            print(i.filename, i.file_size, i.compress_size)
    elif cmd == "get":
        member, outfile = sys.argv[3], sys.argv[4]
        with open(outfile, "wb") as o:
            o.write(z.read(member))
    print("fetched bytes:", f.fetched, file=sys.stderr)
