#!/usr/bin/env python3
"""Integration test for app.nextcloud.NextcloudArchiver against real Nextcloud."""

from __future__ import annotations

import base64
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.nextcloud import NextcloudArchiver  # noqa: E402

BASE_URL = "https://cloud.savorcare.com"
ENV_FILE = Path("/tmp/nc_bot.env")


def load_env(path: Path) -> dict[str, str]:
    if not path.exists():
        raise RuntimeError(f"Missing credentials file: {path}")
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip("'\"")
    return values


def basic_auth_header(user: str, password: str) -> str:
    token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
    return f"Basic {token}"


def verify_webdav_read(user: str, password: str, rel_path: str) -> tuple[int, str]:
    user_enc = urllib.parse.quote(user, safe="")
    path_enc = urllib.parse.quote(rel_path.lstrip("/"), safe="/")
    url = f"{BASE_URL}/remote.php/dav/files/{user_enc}/{path_enc}"
    req = urllib.request.Request(
        url,
        headers={"Authorization": basic_auth_header(user, password)},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return int(resp.status), resp.read().decode("utf-8")


def verify_webdav_propfind(user: str, password: str, rel_dir: str) -> int:
    user_enc = urllib.parse.quote(user, safe="")
    dir_enc = urllib.parse.quote(rel_dir.lstrip("/"), safe="/")
    url = f"{BASE_URL}/remote.php/dav/files/{user_enc}/{dir_enc}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": basic_auth_header(user, password),
            "Depth": "0",
        },
        method="PROPFIND",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return int(resp.status)


def verify_ocs_group_share(user: str, password: str, folder: str, group: str) -> dict | None:
    query = urllib.parse.urlencode({"path": f"/{folder}", "format": "json"})
    url = f"{BASE_URL}/ocs/v2.php/apps/files_sharing/api/v1/shares?{query}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": basic_auth_header(user, password),
            "OCS-APIRequest": "true",
            "Accept": "application/json",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    for item in payload.get("ocs", {}).get("data") or []:
        if item.get("share_type") == 1 and item.get("share_with") == group:
            return item
    return None


def main() -> int:
    env = load_env(ENV_FILE)
    user = env.get("NC_BOT_USER", "")
    password = env.get("NC_BOT_PASS", "")
    if not user or not password:
        print("FAIL: NC_BOT_USER or NC_BOT_PASS missing in /tmp/nc_bot.env")
        return 1

    archiver = NextcloudArchiver(
        base_url=BASE_URL,
        username=user,
        password=password,
    )
    if not archiver.enabled:
        print("FAIL: NextcloudArchiver.enabled is False")
        return 1

    test_md = (
        "# 归档联调测试\n\n"
        "## 会议概览\n"
        "本次联调测试验证 Nextcloud WebDAV 归档、部门只读共享及 Talk 群消息推送是否正常工作。\n\n"
        "## 行动项\n"
        "- 检查 minutes.md 与 meta.json 上传结果\n"
    )
    test_transcript = "发言人A: 大家好，开始归档联调测试。\n发言人B: 收到，确认测试结果。\n"

    rooms = archiver.rooms()
    target = next((r for r in rooms if r["token"] == "9bcrcv4n"), None)
    if target is None:
        print("FAIL: bot is not a participant of Talk room 9bcrcv4n")
        print("rooms:", rooms)
        return 1

    result = archiver.archive_room(
        room_token="9bcrcv4n",
        markdown=test_md,
        title="归档联调测试",
        transcript=test_transcript,
        meta={"source": "test_nextcloud.py"},
        push_talk=True,
    )

    folder = result["folder"]
    room_folder = result["room"]["folder"]
    minutes_rel = f"{folder.lstrip('/')}/minutes.md"

    checks: list[tuple[str, bool, str]] = []

    # 1. Room folder exists via WebDAV PROPFIND
    propfind_status = verify_webdav_propfind(user, password, room_folder)
    checks.append(("room_folder_exists", propfind_status in (200, 207), f"HTTP {propfind_status}"))

    # 2. minutes.md is readable via WebDAV
    read_status, read_text = verify_webdav_read(user, password, minutes_rel)
    minutes_ok = read_status == 200 and "## 会议概览" in read_text
    checks.append(("minutes_md_readable", minutes_ok, f"HTTP {read_status}, len={len(read_text)}"))

    # 3. Every group participant of the room has a read-only share.
    for group in target.get("groups") or []:
        share_item = verify_ocs_group_share(user, password, room_folder, group)
        share_ok = share_item is not None and share_item.get("permissions") == 1
        checks.append(
            (
                f"ocs_group_share_{group}",
                share_ok,
                f"share_id={share_item.get('id') if share_item else None}, permissions={share_item.get('permissions') if share_item else None}",
            )
        )

    # 4. Talk message id returned
    talk = result.get("talk") or {}
    talk_ok = bool(talk.get("ok") and talk.get("message_id"))
    checks.append(("talk_message_sent", talk_ok, f"room={talk.get('room')}, message_id={talk.get('message_id')}, error={talk.get('error')}"))

    all_passed = all(ok for _, ok, _ in checks)
    print(f"Room:           {target.get('name')} ({target.get('token')})")
    print(f"Archive folder: {folder}")
    print(f"Archive URL:    {result.get('url')}")
    print(f"Files:          {result.get('files')}")
    for name, ok, detail in checks:
        status_str = "PASS" if ok else "FAIL"
        print(f"[{status_str}] {name}: {detail}")
    print(f"OVERALL: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
