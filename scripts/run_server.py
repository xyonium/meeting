#!/usr/bin/env python3
"""Start the service, over HTTPS when a certificate is available.

Recording only works in a secure context, so this launcher:

1. generates a self-signed certificate (with SANs for every local address) if none
   exists yet;
2. serves the app over TLS on ``--port`` when the certificate is present;
3. falls back to plain HTTP with a loud warning when it is not, so file upload and
   transcription still work -- only the record button is disabled in that case.

One process serves one scheme. Running both would split the in-memory recording
registry between two processes, and a browser that opened a socket against instance A
could then "stop" against instance B and lose the track.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Running `python3 /app/scripts/run_server.py` puts the *script* directory on sys.path,
# not the project root, so the `app` package would not import. Add the root explicitly
# and hand uvicorn the app object instead of an import string for the same reason.
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def ensure_cert(cert_dir: Path, force: bool = False) -> tuple[Path, Path] | tuple[None, None]:
    cert, key = cert_dir / "cert.pem", cert_dir / "key.pem"
    if cert.exists() and key.exists() and not force:
        return cert, key
    script = HERE / "make_cert.py"
    if not script.exists():
        return None, None
    res = subprocess.run([sys.executable, str(script), "--out", str(cert_dir)]
                         + (["--force"] if force else []))
    if res.returncode != 0 or not cert.exists():
        return None, None
    return cert, key


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8920")))
    ap.add_argument("--cert-dir", default=os.environ.get("CERT_DIR", "/data/certs"))
    ap.add_argument("--http", action="store_true",
                    help="force plain HTTP even if a certificate exists")
    ap.add_argument("--behind-proxy", action="store_true",
                    help="TLS is terminated by a reverse proxy (Traefik); serve plain HTTP "
                         "and skip local certificate generation")
    ap.add_argument("--regen-cert", action="store_true")
    args = ap.parse_args()

    import uvicorn

    kwargs = {}
    cert = key = None
    if args.behind_proxy:
        # The proxy already gives the browser a trusted certificate, so the app is an
        # origin server on plain HTTP. Generating a local CA here would be pointless --
        # worse, it would make the proxy talk TLS to a self-signed backend.
        args.http = True
        print("[serve] 反向代理模式：TLS 由代理终止，本服务走 HTTP", file=sys.stderr)
    elif not args.http:
        cert, key = ensure_cert(Path(args.cert_dir), args.regen_cert)

    if cert and key:
        kwargs = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
        scheme = "https"
    elif args.behind_proxy:
        scheme = "http"
    else:
        scheme = "http"
        print("!" * 72, file=sys.stderr)
        print("! 没有可用证书，将以 HTTP 启动：浏览器会禁止麦克风采集（录音按钮不可用）。", file=sys.stderr)
        print("! 文件上传与转写不受影响。要启用录音请生成证书后重启。", file=sys.stderr)
        print("!" * 72, file=sys.stderr)

    print(f"[serve] {scheme}://{args.host}:{args.port}", file=sys.stderr)
    if scheme == "https":
        print(f"[serve] 证书目录 {args.cert_dir}：把其中的 rootCA.pem 装到每台会议室 PC 的"
              "「受信任的根证书颁发机构」（或运行 install-win.bat），之后地址栏不再有警告。",
              file=sys.stderr)

    from app.main import app as fastapi_app

    uvicorn.run(fastapi_app, host=args.host, port=args.port, workers=1, **kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
