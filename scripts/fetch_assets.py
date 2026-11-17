"""把 Isaac 6.0 CDN 上指定目录镜像到本地，避免 Kit 在受限网络下挂起。

用法:
    python3 scripts/fetch_assets.py
"""

import os
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(ROOT, "assets", "mirror")

PREFIXES = [
    "Assets/Isaac/6.0/Isaac/Environments/Simple_Warehouse/",
    "Assets/Isaac/6.0/Isaac/Robots/NVIDIA/NovaCarter/",
]
REL_PREFIX = "Assets/Isaac/6.0/"


def list_keys(prefix):
    keys = []
    token = None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(urllib.request.urlopen(BASE + "?" + urllib.parse.urlencode(q), timeout=60).read())
        for c in root.iter():
            if c.tag.endswith("}Contents"):
                keys.append((c.findtext("{*}Key"), int(c.findtext("{*}Size") or 0)))
        t = root.find("{*}NextContinuationToken")
        token = t.text if t is not None else None
        if not token:
            return keys


def fetch(key, size):
    rel = key[len(REL_PREFIX):] if key.startswith(REL_PREFIX) else key
    dst = os.path.join(DST, rel)
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return "skip", key, 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    with urllib.request.urlopen(BASE + key, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dst)
    return "ok", key, size


def main():
    jobs = []
    for p in PREFIXES:
        ks = list_keys(p)
        print(f"{p}: {len(ks)} files, {sum(s for _, s in ks)/1e6:.1f} MB", flush=True)
        jobs += ks

    done = failed = 0
    total = sum(s for _, s in jobs)
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(fetch, k, s) for k, s in jobs]
        for f in as_completed(futs):
            try:
                status, key, size = f.result()
                done += 1
                if done % 200 == 0:
                    print(f"  {done}/{len(jobs)} files", flush=True)
            except Exception as e:
                failed += 1
                print(f"  FAIL {e}", flush=True)
    print(f"done: {done} files, {total/1e6:.1f} MB, failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
