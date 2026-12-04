#!/usr/bin/env python3
"""Stream real speech through the recording protocol, then transcribe it.

This is the closest thing to a browser test without a browser: it replays a real WAV
into 100 ms dual-track packets exactly as the worklet would produce them, waits for the
recording to be finalised, then asks the service to transcribe it. Success means the
packet protocol, the seq-offset writer, the WAV finalisation and the ASR pipeline all
agree with each other.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import ssl
import struct
import urllib.request
import wave

import websockets

MAGIC = 0xA55A
FRAME = 1600
TB = FRAME * 2


def make_packet(seq: int, mic: bytes, sys_: bytes, mask: int = 3) -> bytes:
    return (struct.pack("<HIBB", MAGIC, seq, mask, 0)
            + mic.ljust(TB, b"\x00")[:TB] + sys_.ljust(TB, b"\x00")[:TB])


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="https://127.0.0.1:8920")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--id", default="speechtest")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--insecure", action="store_true")
    args = ap.parse_args()

    ctx = None
    if args.insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    def call(path: str, payload: dict = None, method: str = "POST") -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(args.base + path, data=data,
                                     headers={"Content-Type": "application/json"},
                                     method=method)
        with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
            return json.loads(r.read().decode())

    with wave.open(args.wav) as w:
        assert w.getframerate() == 16000, f"need 16 kHz mono, got {w.getframerate()}"
        assert w.getnchannels() == 1
        pcm = w.readframes(int(args.seconds * 16000))
    total_packets = len(pcm) // TB
    print(f"source: {len(pcm)/32000:.1f}s -> {total_packets} packets")

    call("/v1/recordings", {"id": args.id})
    ws_url = args.base.replace("https", "wss").replace("http", "ws") + f"/ws/record/{args.id}/dual"
    kw = {"max_size": None}
    if ctx:
        kw["ssl"] = ctx

    async with websockets.connect(ws_url, **kw) as ws:
        hello = json.loads(await ws.recv())
        start = hello["acked_seq"] + 1
        print(f"resume at seq {start}")
        for i in range(total_packets):
            chunk = pcm[i * TB:(i + 1) * TB]
            # Both tracks carry the same audio: the goal here is to exercise the ASR
            # path, not to test speaker separation.
            await ws.send(make_packet(start + i, chunk, chunk))
            if (i + 1) % 50 == 0:
                await ws.recv()
        await ws.send(json.dumps({"action": "flush_request"}))
        await ws.send(json.dumps({"action": "finish"}))
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
            if m.get("status") == "flushed":
                print("flushed:", m)
                break

    res = call(f"/v1/recordings/{args.id}/stop")
    print("stopped:", res["duration_sec"], "s")

    job = call(f"/v1/recordings/{args.id}/transcribe", {"max_speakers": 4})
    print("job:", job)

    for _ in range(120):
        await asyncio.sleep(2)
        st = call(f"/v1/jobs/{job['job_id']}?include_result=false", method="GET")
        print(f"  {st['status']:8s} {st['stage']} {st['elapsed_sec']}s")
        if st["status"] in ("done", "error"):
            break

    if st["status"] == "error":
        print("ERROR:", st["error"])
        return 1

    full = call(f"/v1/jobs/{job['job_id']}", method="GET")
    result = full.get("result") or {}
    turns = result.get("turns") or []
    print(f"\nspeakers={result.get('num_speakers')} turns={len(turns)} "
          f"chars={sum(len(t.get('text') or '') for t in turns)}")
    for t in turns[:5]:
        print(f"  [{t['start']:6.1f}s] {t['speaker_label']}: {(t['text'] or '')[:44]}")
    ok = len(turns) > 0 and sum(len(t.get("text") or "") for t in turns) > 100
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
