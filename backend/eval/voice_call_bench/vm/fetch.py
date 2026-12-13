"""Download the benchmark calls' recordings from S3 into /skit/voicebench/audio/<interaction id>.<ext>.

Reads calls_manifest.txt (prefix folders + the first 8 characters of each file name); each full name is
found by listing that prefix. Skips files already downloaded. Writes out/fetch_log.json.
"""
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("VB_ROOT", "/skit/voicebench"))
BUCKET = "us-production-call-recordings"
AWS = ["aws", "--region", "us-east-1"]

lines = (ROOT / "calls_manifest.txt").read_text().splitlines()
prefixes = dict(x.split("=", 1) for x in next(l for l in lines if l.startswith("PREFIX")).split()[1:])
calls = [x.split(":") for x in next(l for l in lines if l.startswith("CALLS")).split()[1:]]


def fetch(call):
    cid, k, head, _ext = call
    prefix = prefixes[k]
    done = list((ROOT / "audio").glob(f"{cid}.*"))
    if done:
        return cid, "already here", done[0].name
    ls = subprocess.run([*AWS, "s3", "ls", f"s3://{BUCKET}/{prefix}/{head}"], capture_output=True, text=True)
    names = [ln.split()[-1] for ln in ls.stdout.splitlines() if ln.strip()]
    if len(names) != 1:
        return cid, f"{len(names)} files match ({ls.stderr.strip()[:200]})", None
    dest = ROOT / "audio" / f"{cid}{Path(names[0]).suffix}"
    cp = subprocess.run([*AWS, "s3", "cp", f"s3://{BUCKET}/{prefix}/{names[0]}", str(dest), "--only-show-errors"],
                        capture_output=True, text=True)
    if cp.returncode != 0:
        return cid, f"copy failed: {cp.stderr.strip()[:200]}", None
    return cid, "downloaded", dest.name


with ThreadPoolExecutor(8) as pool:
    results = list(pool.map(fetch, calls))
log = [{"call": cid, "status": status, "file": f} for cid, status, f in results]
json.dump(log, open(ROOT / "out" / "fetch_log.json", "w"), indent=1)
ok = [r for r in log if r["file"]]
print(f"{len(ok)} of {len(calls)} recordings present; problems: {[(r['call'], r['status']) for r in log if not r['file']][:10]}")
size = sum((ROOT / "audio" / r["file"]).stat().st_size for r in ok)
print(f"total size {size / 1e9:.2f} GB")
