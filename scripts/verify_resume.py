#!/usr/bin/env python3
"""Verify that a dropped connection resumes at the exact sequence number on disk."""
import argparse
import asyncio
import json
import ssl
import struct
import urllib.request
import wave

import websockets

BASE = "http://127.0.0.1:8920"
WS = "ws://127.0.0.1:8920/ws/record/resumetest/dual"
SSL_CTX = None
MAGIC = 0xA55A
FRAME = 1600
TB = FRAME * 2
PKT = 8 + TB * 2


def pkt(seq, mic=b"", sys_=b""):
    return (struct.pack("<HIBB", MAGIC, seq, 3, 0)
            + mic.ljust(TB, b"\x00")[:TB] + sys_.ljust(TB, b"\x00")[:TB])


def post(path, payload):
    r = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                               headers={"Content-Type": "application/json"}, method="POST")
    return json.loads(urllib.request.urlopen(r, timeout=30, context=SSL_CTX).read().decode())


async def read_flush(ws, timeout=10.0):
    """Skip the periodic acks and wait for the flush reply specifically."""
    while True:
        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=timeout))
        if msg.get("status") == "flushed":
            return msg


async def main():
    info = post("/v1/recordings", {"id": args.id})
    print("start ack:", info["acked_seq"])
    tone = struct.pack("<h", 8000) * FRAME

    kw = {"max_size": None}
    if SSL_CTX is not None:
        kw["ssl"] = SSL_CTX
    async with websockets.connect(WS, **kw) as ws:
        hello1 = json.loads(await ws.recv())
        print("hello1:", hello1)
        # Must continue from what the server already holds, otherwise every packet is a
        # duplicate and the test proves nothing about writing.
        first = hello1["acked_seq"] + 1
        for i in range(first, first + 20):
            await ws.send(pkt(i, tone, tone))
        await ws.send(json.dumps({"action": "flush_request"}))
        print("flush1:", await read_flush(ws))
    print("dropped after 20 packets (2.0s)")

    kw = {"max_size": None}
    if SSL_CTX is not None:
        kw["ssl"] = SSL_CTX
    async with websockets.connect(WS, **kw) as ws:
        hello = json.loads(await ws.recv())
        nxt = hello["acked_seq"] + 1
        print("hello2 acked_seq:", hello["acked_seq"], "-> resume at seq", nxt)
        for i in range(nxt, nxt + 20):
            await ws.send(pkt(i, tone, tone))
        await ws.send(json.dumps({"action": "flush_request"}))
        print("flush2:", await read_flush(ws))

    res = post(f"/v1/recordings/{args.id}/stop", {})
    print("stopped duration:", res["duration_sec"], "s")
    for t in ("mic", "system"):
        with wave.open(res["tracks"][t]) as w:
            print("  %s: %d frames = %.2fs" % (t, w.getnframes(), w.getnframes() / 16000))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8920")
    ap.add_argument("--insecure", action="store_true")
    ap.add_argument("--id", default="resumetest")
    args = ap.parse_args()
    BASE = args.base.rstrip("/")
    WS = BASE.replace("https", "wss").replace("http", "ws") + f"/ws/record/{args.id}/dual"
    if args.insecure:
        SSL_CTX = ssl.create_default_context()
        SSL_CTX.check_hostname = False
        SSL_CTX.verify_mode = ssl.CERT_NONE
    asyncio.run(main())
