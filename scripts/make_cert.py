#!/usr/bin/env python3
"""Create a local CA and a server certificate for microphone capture.

Why a CA and not a bare self-signed cert
----------------------------------------
`getUserMedia` / `getDisplayMedia` need a secure context, so the page must be served
over HTTPS. A bare self-signed certificate makes Chrome show an interstitial on every
machine and may re-prompt after a restart -- fine for a developer, useless for a
meeting-room PC operated by non-technical staff.

With a small local CA the root certificate is installed **once** per PC and every
certificate it signs is trusted from then on: the address bar stays clean, and nothing
has to be clicked through. The root lives 10 years and the leaf 5 years, which is also
why this is the practical answer for an IP-only LAN: a locally installed CA is not
subject to the public-CA lifetime limits that cap leaf certificates at 398 days.

Output (in --out):
    rootCA.pem        install this once on each PC (as a Trusted Root)
    rootCA.key        keep private; only needed to issue new server certs
    cert.pem, key.pem the server certificate (SANs include every local IP)
    install-win.bat   double-click as administrator on Windows
    install-mac.sh    run on macOS
"""
from __future__ import annotations

import argparse
import ipaddress
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path


def local_addresses() -> list[str]:
    addrs: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addrs.append(info[4][0])
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        addrs.append(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    out: list[str] = []
    for a in addrs:
        try:
            ip = ipaddress.ip_address(a)
        except ValueError:
            continue
        if ip.is_loopback or ip.is_link_local or ip.is_multicast:
            continue
        if a not in out:
            out.append(a)
    return out


def run(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(cmd)}\n{res.stdout}\n{res.stderr}")


def write_san_config(path: Path, hosts: list[str], ips: list[str]) -> None:
    alt = [f"DNS.{i} = {h}" for i, h in enumerate(hosts, 1)]
    alt += [f"IP.{i} = {ip}" for i, ip in enumerate(ips, 1)]
    path.write_text(
        "[req]\ndefault_bits=2048\nprompt=no\ndefault_md=sha256\n"
        "distinguished_name=dn\n\n[dn]\nCN=meeting-asr\n\n"
        "[alt_names]\n" + "\n".join(alt) + "\n",
        encoding="utf-8",
    )


INSTALL_BAT = """@echo off
REM Install the meeting recorder's local CA so HTTPS is trusted (no browser warning).
REM Needs administrator rights: right-click -> "Run as administrator".
setlocal
set HERE=%~dp0
certutil -addstore -f Root "%HERE%rootCA.pem"
if errorlevel 1 (
  echo [FAILED] Could not install the certificate. Are you running as administrator?
  pause
  exit /b 1
)
echo [OK] Root certificate installed. Restart the browser, then open the recording page.
pause
"""

INSTALL_SH = """#!/bin/sh
# Install the meeting recorder's local CA (macOS). Run: sh install-mac.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
sudo security add-trusted-cert -d -r trustRoot \\
  -k /Library/Keychains/System.keychain "$HERE/rootCA.pem"
echo "[OK] Root certificate installed."
"""

README = """会议录音 HTTPS 证书说明
========================

录音必须在 HTTPS 页面下进行（浏览器安全策略限制），本目录是一次性配置：

1. 在每台会议室 PC 上安装根证书（只需一次，之后永久有效、地址栏无警告）：
   Windows：右键 install-win.bat -> 以管理员身份运行
   macOS  ：sh install-mac.sh

2. 安装后重启浏览器，访问：
   https://<服务器地址>:8920/

3. 证书有效期：根证书 10 年，服务器证书 5 年。
   服务器 IP 变更后需要重新签发服务器证书（根证书不用动）。

不使用 install 脚本也可以手动导入 rootCA.pem 到
「受信任的根证书颁发机构」（本地计算机），效果相同。

rootCA.key 是签发服务器的私钥，请勿外传。
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/certs")
    ap.add_argument("--host", action="append", default=[])
    ap.add_argument("--ip", action="append", default=[])
    ap.add_argument("--ca-days", type=int, default=3650)
    ap.add_argument("--leaf-days", type=int, default=1825)
    ap.add_argument("--force", action="store_true", help="recreate the CA as well")
    ap.add_argument("--self-signed", action="store_true",
                    help="skip the CA and emit a single self-signed certificate")
    args = ap.parse_args()

    openssl = shutil.which("openssl")
    if not openssl:
        print("openssl not found", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cert, key = out / "cert.pem", out / "key.pem"
    ca_cert, ca_key = out / "rootCA.pem", out / "rootCA.key"

    hostname = socket.gethostname()
    hosts = sorted({"localhost", hostname, f"{hostname}.local", *args.host})
    ips = []
    for ip in ["127.0.0.1", *local_addresses(), *args.ip]:
        if ip not in ips:
            ips.append(ip)

    san = out / "san.cnf"
    write_san_config(san, hosts, ips)

    if args.self_signed:
        if cert.exists() and not args.force:
            print(f"[skip] {cert} exists (use --force)")
            return 0
        run([openssl, "req", "-x509", "-nodes", "-newkey", "rsa:2048",
             "-keyout", str(key), "-out", str(cert), "-days", str(args.leaf_days),
             "-config", str(san), "-extensions", "v3"])
        print(f"[ok] self-signed cert -> {cert}")
        return 0

    # ---- root CA (created once, reused afterwards)
    if args.force or not ca_cert.exists():
        run([openssl, "req", "-x509", "-nodes", "-newkey", "rsa:2048",
             "-keyout", str(ca_key), "-out", str(ca_cert), "-days", str(args.ca_days),
             "-subj", "/CN=Meeting Recorder Local CA",
             "-addext", "basicConstraints=critical,CA:TRUE",
             "-addext", "keyUsage=critical,keyCertSign,cRLSign"])
        print(f"[ok] created local CA -> {ca_cert}")

    # ---- server leaf signed by the CA
    csr = out / "server.csr"
    run([openssl, "req", "-new", "-nodes", "-newkey", "rsa:2048",
         "-keyout", str(key), "-out", str(csr), "-config", str(san)])
    ext = out / "leaf.ext"
    # In an -extfile the value must be the inline "DNS:name,IP:addr" form; the
    # "DNS.1=..." numbering is only valid inside a config section.
    alt = [f"DNS:{h}" for h in hosts] + [f"IP:{ip}" for ip in ips]
    ext.write_text(
        "basicConstraints=critical,CA:FALSE\n"
        "keyUsage=critical,digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=serverAuth\n"
        "subjectAltName=" + ",".join(alt) + "\n",
        encoding="utf-8",
    )
    run([openssl, "x509", "-req", "-in", str(csr), "-CA", str(ca_cert), "-CAkey", str(ca_key),
         "-CAcreateserial", "-out", str(cert), "-days", str(args.leaf_days),
         "-sha256", "-extfile", str(ext)])

    os.chmod(key, 0o600)
    os.chmod(ca_key, 0o600)
    (out / "install-win.bat").write_text(INSTALL_BAT, encoding="utf-8")
    (out / "install-mac.sh").write_text(INSTALL_SH, encoding="utf-8")
    os.chmod(out / "install-mac.sh", 0o755)
    (out / "README.txt").write_text(README, encoding="utf-8")

    print(f"[ok] server cert -> {cert}  (signed by {ca_cert.name})")
    print(f"     hosts: {', '.join(hosts)}")
    print(f"     ips  : {', '.join(ips)}")
    print(f"     CA {args.ca_days}d / leaf {args.leaf_days}d")
    print()
    print("下一步：把 rootCA.pem 装到每台会议室 PC 的「受信任的根证书颁发机构」，")
    print("        或直接运行本目录下的 install-win.bat（Windows）/ install-mac.sh（macOS）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
