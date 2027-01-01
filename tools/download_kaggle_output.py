#!/usr/bin/env python3
"""Resumable downloader for Kaggle kernel output files.

The official Kaggle CLI does not resume large downloads reliably. This tool
asks the Kaggle API for fresh signed URLs and downloads with HTTP Range
requests, appending to a .part file and atomically renaming when complete.

Auth: set KAGGLE_API_TOKEN (or have ~/.kaggle/kaggle.json configured).

Usage:
  python tools/download_kaggle_output.py OWNER SLUG FILE_NAME [OUT_PATH] [--version N]
"""
import argparse
import os
import shutil
import sys
import time

import requests
from kaggle import api as _api

_mod = sys.modules[type(_api).__module__]
ApiListKernelSessionOutputRequest = _mod.ApiListKernelSessionOutputRequest


def get_url(owner, slug, name):
    with _api.build_kaggle_client() as k:
        req = ApiListKernelSessionOutputRequest()
        req.user_name = owner
        req.kernel_slug = slug
        _api._set_paging(req, 100, None)
        resp = k.kernels.kernels_api_client.list_kernel_session_output(req)
        for it in resp.files or []:
            if it.file_name == name:
                return it.url
    raise RuntimeError("file %r not found in kernel %s/%s output" % (name, owner, slug))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("owner")
    ap.add_argument("slug")
    ap.add_argument("name")
    ap.add_argument("out", nargs="?", default=None)
    args = ap.parse_args()
    _api.authenticate()
    out = args.out or os.path.basename(args.name)
    part = out + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    print("start", time.strftime("%H:%M:%S"), "resume bytes:", have, flush=True)
    for attempt in range(1, 500):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            url = get_url(args.owner, args.slug, args.name)
            headers = {"Range": "bytes=%d-" % have} if have else {}
            with requests.get(url, headers=headers, stream=True, timeout=120) as r:
                if r.status_code == 416:
                    break
                if r.status_code not in (200, 206):
                    raise RuntimeError("HTTP %d" % r.status_code)
                if have and r.status_code == 200:
                    have = 0
                    open(part, "wb").close()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                got = 0
                t0 = time.time()
                with open(part, mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
                            got += len(chunk)
                print("attempt %d: +%.1f MB in %.1fs (%.2f MB/s) total %.1f MB" % (
                    attempt, got / 1e6, time.time() - t0, got / 1e6 / max(0.01, time.time() - t0),
                    os.path.getsize(part) / 1e6), flush=True)
            break
        except Exception as ex:
            print("attempt %d error: %r" % (attempt, ex), flush=True)
            time.sleep(min(30, 3 + attempt))
    final = os.path.getsize(part) if os.path.exists(part) else 0
    print("DOWNLOAD_DONE %.0f bytes -> %s" % (final, out), flush=True)
    shutil.move(part, out) if os.path.exists(part) else None


if __name__ == "__main__":
    main()
