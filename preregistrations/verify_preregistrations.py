#!/usr/bin/env python3
"""Verify SHA-256 and Git blob SHA-1 (git hash-object) parity of archived preregistration files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent


def git_blob_sha1(raw: bytes) -> str:
    header = f"blob {len(raw)}\0".encode("ascii")
    return hashlib.sha1(header + raw).hexdigest()


def main() -> int:
    prov = json.loads((HERE / "PREREGISTRATION_PROVENANCE.json").read_text(encoding="utf-8"))
    blobs = prov["protocol_blobs"]
    for item in blobs:
        p = REPO_ROOT / item["archived_file"]
        raw = p.read_bytes()
        got_sha256 = hashlib.sha256(raw).hexdigest()
        got_blob = git_blob_sha1(raw)
        if len(raw) != int(item["bytes"]):
            raise AssertionError(f"Byte-length mismatch for {p.name}: {len(raw)} != {item['bytes']}")
        if got_sha256 != item["sha256"]:
            raise AssertionError(f"SHA-256 mismatch for {p.name}: {got_sha256} != {item['sha256']}")
        if got_blob != item["git_blob_sha1"]:
            raise AssertionError(f"Git blob SHA-1 mismatch for {p.name}: {got_blob} != {item['git_blob_sha1']}")
        print(f"  [OK] {p.name:<52} | blob={got_blob[:12]}... | sha256={got_sha256[:12]}...")
    print(f"PREREGISTRATION BLOB VERIFICATION: PASS ({len(blobs)}/{len(blobs)} byte-exact protocol snapshots)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
