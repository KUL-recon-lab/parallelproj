"""Download a data set of the PETRIC challenges (for the examples in docs/examples/07_real_data).

The data of PETRIC 1 (2024) and PETRIC 2 (2025) are published at
https://petric.tomography.stfc.ac.uk (``/data`` and ``/2/data``).  This
script downloads all files of one data set (recursively, without the
``*.png`` previews) into ``<outdir>/<dataset>``; existing files of the same
size are skipped.

Usage::

    python scripts/download_petric_data.py --list
    python scripts/download_petric_data.py Siemens_mMR_NEMA_IQ --version 1 --outdir data
    python scripts/download_petric_data.py GE_DMI3_Torso --version 1 --outdir data1

The data sets are a few hundred MB (non-TOF) up to several GB (TOF).  Please
cite the PETRIC challenge and respect the licence of the data (see the
README of the data sets and https://github.com/SyneRBI/PETRIC).
"""

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

URL = "https://petric.tomography.stfc.ac.uk"
API = {"1": f"{URL}/data/api", "2": f"{URL}/2/data/api"}


def login(api: str) -> str:
    """anonymous token of the file server"""
    req = urllib.request.Request(f"{api}/login", data=b"{}", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode()


def get_json(api: str, token: str, path: str) -> dict:
    req = urllib.request.Request(f"{api}/resources/{path}", headers={"X-Auth": token})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def list_files(api: str, token: str, path: str) -> list[tuple[str, int]]:
    """all files (path, size) below ``path``, recursively"""
    files = []
    for item in get_json(api, token, path.rstrip("/") + "/").get("items", []):
        p = f"{path.rstrip('/')}/{item['name']}"
        if item["isDir"]:
            files += list_files(api, token, p)
        else:
            files.append((p, int(item["size"])))
    return files


def download(api: str, token: str, path: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(f"{api}/raw/{path}", headers={"X-Auth": token})
    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    tmp.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", nargs="?", help="name of the data set, e.g. Siemens_mMR_NEMA_IQ")
    parser.add_argument("--version", choices=["1", "2"], default="2", help="PETRIC 1 (2024) or 2 (2025), default 2")
    parser.add_argument("--outdir", type=Path, default=Path("data"))
    parser.add_argument("--list", action="store_true", help="list the data sets and exit")
    parser.add_argument("--with_png", action="store_true", help="also download the *.png previews")
    args = parser.parse_args()

    api = API[args.version]
    token = login(api)
    if args.list or args.dataset is None:
        names = [i["name"] for i in get_json(api, token, "")["items"] if i["isDir"]]
        print(f"data sets of PETRIC {args.version}:\n  " + "\n  ".join(sorted(names)))
        return

    files = [(p, s) for p, s in list_files(api, token, args.dataset) if args.with_png or not p.endswith(".png")]
    if not files:
        sys.exit(f"no files found for '{args.dataset}' in PETRIC {args.version} (try --list)")
    total = sum(s for _, s in files)
    print(f"{args.dataset}: {len(files)} files, {total / 1e9:.2f} GB -> {args.outdir / args.dataset}")
    for p, size in sorted(files, key=lambda f: f[1]):
        dest = args.outdir / p
        if dest.exists() and dest.stat().st_size == size:
            continue
        print(f"  {p} ({size / 1e6:.1f} MB)", flush=True)
        download(api, token, p, dest)


if __name__ == "__main__":
    main()
