#!/usr/bin/env python3
"""End-to-end verification of the recording path, without a browser.

Impersonates the page: creates a recording, streams dual-track packets over the same
WebSocket the real client uses, then checks the two WAV files are valid, equal in
length, and sample-aligned. Also exercises replay and resume, which are the parts that
are impossible to verify by clicking around in a browser.

Audio is synthesised so the check is deterministic: 440 Hz on the mic track and 880 Hz
on the system track, with the system track starting late to prove the leading silence
is inserted (not a shift).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import struct
import sys
import wave

import websockets

MAGIC = 0xA55A
FRAME = 1600
TRACK_BYTES = FRAME * 2
PACKET = 8 + TRACK_BYTES * 2


def make_packet(seq: int, mic: bytes, sys_: bytes, mask: int = 3) -> bytes:
    return (struct.pack("<HIBB", MAGIC, seq, mask, 0)
            + mic.ljust(TRACK_BYTES, b"\x00")[:TRACK_BYTES]
            + sys_.ljust(TRACK_BYTES, b"\x00")[:TRACK_BYTES])


def tone(freq: float, n: int, rate: int = 16000, amp: float = 0.4, phase0: float = 0.0) -> bytes:
    out = bytearray()
    for i in range(n):
        v = amp * math.sin(2 * math.pi * freq * (i / rate) + phase0)
        out += struct.pack("<h", max(-32768, min(32767, int(v * 32767))))
    return bytes(out)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8920")
    ap.add_argument("--id", default="selftest-rec")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--system-from", type=float, default=2.0)
    ap.add_argument("--insecure", action="store_true",
                    help="skip TLS verification (self-signed / local CA not yet installed)")
    args = ap.parse_args()

    import ssl
    import urllib.request

    ssl_ctx = None
    if args.insecure:
        ssl_ctx = ssl.create_default_context()
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl.CERT_NONE

    def post(path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            args.base + path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=30, context=ssl_ctx) as r:
            return json.loads(r.read().decode())

    info = post("/v1/recordings", {"id": args.id})
    print(f"created: {info}")
    start_seq = info["acked_seq"] + 1

    n_packets = int(round(args.seconds * 10))
    sys_from_pkt = int(round(args.system_from * 10))
    ws_url = args.base.replace("http", "ws") + f"/ws/record/{args.id}/dual"

    acks = []
    ws_kwargs = {"max_size": None}
    if args.insecure:
        ws_kwargs["ssl"] = ssl_ctx
    async with websockets.connect(ws_url, **ws_kwargs) as ws:
        hello = json.loads(await ws.recv())
        print(f"server resume ack={hello['acked_seq']} packet_size={hello['packet_size']}")

        for i in range(n_packets):
            seq = start_seq + i
            mic = tone(440, FRAME, phase0=0.0)
            sys_ = tone(880, FRAME) if i >= sys_from_pkt else b""
            await ws.send(make_packet(seq, mic, sys_, mask=3 if i >= sys_from_pkt else 1))
            if (i + 1) % 10 == 0:
                msg = json.loads(await ws.recv())
                acks.append(msg.get("ack"))
        # duplicate replay of the last 10 packets must not corrupt anything
        for i in range(max(0, n_packets - 10), n_packets):
            seq = start_seq + i
            await ws.send(make_packet(seq, tone(440, FRAME), tone(880, FRAME)))
        await ws.send(json.dumps({"action": "flush_request"}))
        await ws.send(json.dumps({"action": "finish"}))
        try:
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), timeout=3))
                if m.get("status") == "flushed":
                    print(f"flush: {m}")
                    break
        except asyncio.TimeoutError:
            pass

    res = post(f"/v1/recordings/{args.id}/stop", {})
    print(f"stopped: {res}")

    ok = True
    rate = 16000
    frames = {}
    for track in ("mic", "system"):
        path = res["tracks"].get(track)
        if not path:
            print(f"[!!] {track}.wav missing")
            ok = False
            continue
        with wave.open(path) as w:
            assert w.getnchannels() == 1, w.getnchannels()
            assert w.getframerate() == rate, w.getframerate()
            assert w.getsampwidth() == 2
            frames[track] = w.getnframes()
            dur = w.getnframes() / w.getframerate()
            expected = args.seconds
            print(f"  {track}: frames={w.getnframes()} duration={dur:.2f}s (expected {expected:.2f}s)")
            if abs(dur - expected) > 0.35:
                print(f"[!!] {track} duration off by {dur - expected:+.2f}s")
                ok = False

    if "mic" in frames and "system" in frames:
        if frames["mic"] != frames["system"]:
            print(f"[!!] tracks not aligned: mic={frames['mic']} system={frames['system']}")
            ok = False
        else:
            print(f"  tracks aligned sample-for-sample ({frames['mic']} frames)")

    # Leading silence on the system track proves the timeline, not just the total.
    if res["tracks"].get("system") and args.system_from > 0:
        with wave.open(res["tracks"]["system"]) as w:
            lead = int(args.system_from * rate)
            chunk = w.readframes(min(lead - 100, w.getnframes()))
            nonzero = sum(1 for i in range(0, len(chunk), 2) if chunk[i:i + 2] != b"\x00\x00")
            print(f"  system leading silence: {nonzero} non-zero samples "
                  f"before {args.system_from}s (expect 0)")
            if nonzero:
                ok = False

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
