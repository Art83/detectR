"""
Fetch MaxQuant result tables for Wang et al. 2019 Mol Syst Biol (PXD010154) into
data/Wang2019/<name>/
"""
import io
import sys
import time
import shutil
import tempfile
import zipfile
from pathlib import Path

import requests

BASE = "https://ftp.pride.ebi.ac.uk/pride/data/archive/2019/07/PXD010154/"
COMBINED = "30healthy_human_tissues_fullproteome_Ensembl_txt.zip"
FILES = {
    "Liver": "P012502", "Spleenl": "P013114", "Stomach": "P013128", "Brain": "P013129",
    "Lung": "P013163", "Testis": "P013164", "Duodenum": "P013187", "SmallIntestine": "P013188",
    "UrinaryBladder": "P013196", "GallBladder": "P013197", "Esophagus": "P013198",
    "Heart": "P013201", "Thyroid": "P013385", "Endometrium": "P013386", "Colon": "P013387",
    "FallopianTube": "P013559", "Kidney": "P013560", "SmoothMuscle": "P013562",
    "Prostate": "P013675", "Appendix": "P013677", "Pancreas": "P013678", "Ovary": "P013679",
    "Placenta": "P013680", "Rectum": "P013681", "Fat": "P015159", "LymophNode": "P015160",
    "SalivaryGland": "P015161", "AdrenalGland": "P015424", "Tonsil": "P010747",
}
# MaxQuant tables we want, matched on the start of the file name
WANT = ("proteinGroups", "peptides.txt", "parameters.txt", "summary.txt", "experimentalDesign")
OUT = Path(__file__).resolve().parents[1] / "data" / "Wang2019"
TRIES = 6


def url_for(name):
    return BASE + (COMBINED if name == "combined" else f"{FILES[name]}_{name}_fullproteome_RNAseq_txt.zip")


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, read by HTTP range requests with retries."""

    def __init__(self, url, session):
        self.url, self.s, self.pos, self.fetched = url, session, 0, 0
        h = self._retry(lambda: session.head(url, timeout=60, allow_redirects=True))
        self.size = int(h.headers["Content-Length"])

    @staticmethod
    def _retry(call):
        for i in range(TRIES):
            try:
                r = call()
                r.raise_for_status()
                return r
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
                if i == TRIES - 1:
                    raise
                time.sleep(2 ** i)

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
        for i in range(TRIES):   # a dropped connection can return a short body with status 206
            r = self._retry(lambda: self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=300))
            if r.status_code == 206 and len(r.content) == want:
                break
            if r.status_code != 206 or i == TRIES - 1:
                raise IOError(f"range request returned status {r.status_code} and {len(r.content)} of {want} bytes")
            time.sleep(2 ** i)
        b[:want] = r.content
        self.pos += want
        self.fetched += want
        return want


def wanted(member):
    name = Path(member.filename).name
    return any(name.startswith(w) for w in WANT) and not member.is_dir()


def listing(z, dest):
    lines = [f"{i.file_size / 1e6:10.1f} MB  {i.filename}" for i in z.infolist()]
    (dest / "zip_contents.txt").write_text("\n".join(lines) + "\n")
    return lines


def extract(z, dest):
    got = []
    for info in z.infolist():
        if wanted(info):
            with z.open(info) as src, open(dest / Path(info.filename).name, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            got.append(Path(info.filename).name)
    return got


def by_range(name, session, list_only):
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    f = HttpRangeFile(url_for(name), session)
    with zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 22)) as z:
        lines = listing(z, dest)
        got = [] if list_only else extract(z, dest)
    return f, lines, got


def by_download(name, session):
    dest = OUT / name
    url = url_for(name)
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "t.zip"
        done = 0
        for i in range(TRIES):
            try:
                hdr = {"Range": f"bytes={done}-"} if done else {}
                with session.get(url, headers=hdr, stream=True, timeout=600) as r:
                    r.raise_for_status()
                    with open(zpath, "ab") as out:
                        for chunk in r.iter_content(1 << 22):
                            out.write(chunk)
                            done += len(chunk)
                break
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                if i == TRIES - 1:
                    raise
                time.sleep(2 ** i)   # resume from `done`
        with zipfile.ZipFile(zpath) as z:
            listing(z, dest)
            return extract(z, dest)


def fetch(name, session, list_only):
    try:
        f, lines, got = by_range(name, session, list_only)
        print(f"{name:15s} {len(lines)} files in zip, see zip_contents.txt  "
              f"({f.fetched / 1e6:.0f} of {f.size / 1e6:.0f} MB read)")
        if list_only:
            print("\n".join("    " + l for l in lines if Path(l.split("MB  ", 1)[1]).name.startswith(WANT)))
        else:
            print(f"{'':15s} fetched: {', '.join(got) or 'nothing matched'}")
        return
    except Exception as e:
        if name == "combined" or list_only:
            print(f"{name:15s} FAILED by range read ({e}); rerun to retry")
            return
        print(f"{name:15s} range read failed ({e}); downloading the whole zip")
    got = by_download(name, session)
    print(f"{name:15s} fetched by full download: {', '.join(got) or 'nothing matched'}")


def main(args):
    list_only = "--list" in args
    names = [a for a in args if a != "--list"]
    bad = [a for a in names if a != "combined" and a not in FILES]
    if bad or not names:
        sys.exit(f"Name one or more of: combined, {', '.join(FILES)}" + (f" (unknown: {', '.join(bad)})" if bad else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    with requests.Session() as s:
        for n in names:
            try:
                fetch(n, s, list_only)
            except Exception as e:
                print(f"{n:15s} FAILED: {e}  (rerun to retry)")


if __name__ == "__main__":
    main(sys.argv[1:])
