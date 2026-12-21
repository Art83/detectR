"""
List a local zip and extract the members whose file names match a pattern, flat into
the zip's own folder.
"""
import re
import sys
import shutil
import zipfile
from pathlib import Path


def main(zpath, pattern=None):
    zpath = Path(zpath)
    rx = re.compile(pattern) if pattern else None
    with zipfile.ZipFile(zpath) as z:
        for i in z.infolist():
            if i.is_dir():
                continue
            name = Path(i.filename).name
            hit = rx is not None and rx.search(name)
            print(f"{'*' if hit else ' '} {i.file_size / 1e6:10.1f} MB  {i.filename}")
            if hit:
                dest = zpath.parent / name
                if dest.exists() and dest.stat().st_size == i.file_size:
                    continue
                with z.open(i) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
    if rx is not None:
        print(f"\nextracted the files marked * into {zpath.parent}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
