"""
Download files of a PRIDE project whose names match a pattern, into data/<folder>/.
"""
import io
import re
import sys
import time
import shutil
import zipfile
from pathlib import Path

import requests

API = "https://www.ebi.ac.uk/pride/ws/archive/v2/projects/{}/files"
TRIES = 6
RANGE_TRIES = 20   # each range read of a zip member is retried on its own


def list_files(acc, s):
    out, page = [], 0
    while True:
        js = s.get(API.format(acc), params={"pageSize": 100, "page": page}, timeout=60).json()
        if not js:
            return out
        out += js
        page += 1


def https_url(f):
    for loc in f.get("publicFileLocations", []):
        if loc["value"].startswith("ftp://"):
            return "https://" + loc["value"][len("ftp://"):]
    raise ValueError(f"no FTP location for {f['fileName']}")


def retry(call):
    for i in range(TRIES):
        try:
            r = call()
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            if i == TRIES - 1:
                raise
            time.sleep(2 ** i)


def download(url, path, size, s):
    # large files on a flaky link drop many times; only attempts that add no bytes count
    # towards the limit, so a download that keeps making progress is never given up
    stalled, last = 0, -1
    while stalled < TRIES:
        done = path.stat().st_size if path.exists() else 0
        if size and done >= size:
            return
        stalled = 0 if done > last else stalled + 1
        last = done
        try:
            hdr = {"Range": f"bytes={done}-"} if done else {}
            with s.get(url, headers=hdr, stream=True, timeout=600) as r:
                r.raise_for_status()
                mode = "ab" if done and r.status_code == 206 else "wb"
                with open(path, mode) as out:
                    for chunk in r.iter_content(1 << 22):
                        out.write(chunk)
            if not size or path.stat().st_size >= size:
                return
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError,
                requests.exceptions.ChunkedEncodingError):
            pass
        time.sleep(min(2 ** stalled, 60))
    raise IOError(f"no progress after {TRIES} tries")


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, read by HTTP range requests."""

    def __init__(self, url, session):
        self.url, self.s, self.pos, self.fetched = url, session, 0, 0
        self.size = int(retry(lambda: session.head(url, timeout=60, allow_redirects=True)).headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        want = end - self.pos + 1
        for i in range(RANGE_TRIES):   # a dropped connection can return a short body with status 206
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=300)
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                r = None
            if r is not None and r.status_code == 206 and len(r.content) == want:
                break
            if (r is not None and r.status_code not in (206, 429, 500, 502, 503, 504)) or i == RANGE_TRIES - 1:
                got = "no answer" if r is None else f"status {r.status_code} and {len(r.content)} of {want} bytes"
                raise IOError(f"range request failed after {i + 1} tries: {got}")
            time.sleep(min(2 ** i, 30))
        b[:want] = r.content
        self.pos += want
        self.fetched += want
        return want


def from_zip(url, out, member_rx, s, list_only):
    f = HttpRangeFile(url, s)
    with zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 22)) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if list_only:
            for i in infos:
                print(f"    {i.file_size / 1e6:10.1f} MB  {i.filename}")
            return
        got = []
        for i in infos:
            name = Path(i.filename).name
            if member_rx.search(name) and name not in got:
                with z.open(i) as src, open(out / name, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                got.append(name)
    print(f"    extracted {', '.join(got) or 'nothing matched'}  ({f.fetched / 1e6:.0f} of {f.size / 1e6:.0f} MB read)")


def main(argv):
    list_only = "--list" in argv
    member = None
    if "--from-zip" in argv:
        k = argv.index("--from-zip")
        member = re.compile(argv[k + 1])
        argv = argv[:k] + argv[k + 2:]
    argv = [a for a in argv if a != "--list"]
    if len(argv) != 3:
        sys.exit(__doc__)
    acc, folder, pattern = argv
    out = Path(__file__).resolve().parents[1] / "data" / folder
    out.mkdir(parents=True, exist_ok=True)
    rx = re.compile(pattern)
    with requests.Session() as s:
        files = [f for f in list_files(acc, s) if rx.search(f["fileName"])]
        print(f"{acc}: {len(files)} files match '{pattern}'")
        for f in sorted(files, key=lambda f: f["fileName"]):
            name, size = f["fileName"], f.get("fileSizeBytes") or 0
            try:
                if member is not None or list_only:
                    print(f"  {name}")
                    from_zip(https_url(f), out, member or re.compile("$^"), s, list_only)
                    continue
                path = out / name
                if path.exists() and size and path.stat().st_size == size:
                    print(f"  {name:45s} already here, skipped")
                    continue
                download(https_url(f), path, size, s)
                print(f"  {name:45s} {path.stat().st_size / 1e6:8.1f} MB")
            except Exception as e:
                print(f"  {name:45s} FAILED: {e}  (rerun to resume)")


if __name__ == "__main__":
    main(sys.argv[1:])
