#!/usr/bin/env python3
"""Check that the mock endpoint accepts and rejects requests at the API's limits.

Usage: mock_limits.py <port>
Sends one request per case and compares the HTTP status with the one the API gives.
Exit 0 only when every case matches.
"""
import http.client
import json
import sys

PORT = int(sys.argv[1])


def row(kind="k", name="n", version="1.0.0", keys=()):
    return {"name": name, "value": 1, "kind": kind, "version": version,
            "context": {k: 1 for k in keys}}


def wide(kind, n):
    """Rows of one kind with n distinct context keys in total, at most 64 per row."""
    names = ["key_%d" % i for i in range(n)]
    return [row(kind, keys=names[i:i + 64]) for i in range(0, n, 64)]


def status(rows):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
    conn.request("PUT", "/v2/runs/limits/results", json.dumps(rows))
    code = conn.getresponse().status
    conn.close()
    return code


TWO_BYTE = "é" * 16384  # 32,768 bytes in 16,384 characters
CASES = [
    ("256 distinct context keys in one kind", wide("a", 256), 202),
    ("257 distinct context keys in one kind", wide("a", 257), 400),
    ("256 keys in one kind and others in a second kind", wide("a", 256) + wide("b", 256), 202),
    ("name of 32,768 bytes", [row(name=TWO_BYTE)], 202),
    ("name of 32,769 bytes", [row(name=TWO_BYTE + "a")], 400),
    ("version of 32,768 bytes", [row(version=TWO_BYTE)], 202),
    ("version of 32,769 bytes", [row(version=TWO_BYTE + "a")], 400),
    ("reserved context key ingested_at", [row(keys=["ingested_at"])], 400),
]

bad = 0
for what, rows, want in CASES:
    got = status(rows)
    if got != want:
        bad += 1
        print("WRONG %s: HTTP %d, expected %d" % (what, got, want))
sys.exit(1 if bad else 0)
