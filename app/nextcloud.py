"""Nextcloud WebDAV + OCS + Talk archiver for meeting minutes.

Uses Python standard library only so the service stays dependency-light.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_DEPARTMENTS_FILE = "/data/departments.json"
_FORBIDDEN_NAME_CHARS_RE = re.compile(r'[/\\:*?"<>|\x00-\x1f\x7f]')
_WHITESPACE_RE = re.compile(r"\s+")
_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


class NextcloudError(Exception):
    """Raised when a Nextcloud configuration or HTTP/network operation fails."""

    def __init__(
        self,
        message: str,
        *,
        method: str | None = None,
        path: str | None = None,
        status: int | None = None,
        body: str | None = None,
    ) -> None:
        self.method = method
        self.path = path
        self.status = status
        self.body = body
        super().__init__(message)


@dataclass(frozen=True)
class RoomConfig:
    """A Talk conversation the bot belongs to.

    The room is the source of truth: its name becomes the archive folder and its
    group/user participants become the read-only share targets.
    """

    token: str
    name: str
    type: int
    groups: tuple[str, ...]
    users: tuple[str, ...]
    folder: str

    def to_dict(self) -> dict[str, object]:
        return {
            "token": self.token,
            "name": self.name,
            "type": self.type,
            "groups": list(self.groups),
            "user_count": len(self.users),
            "folder": self.folder,
        }


@dataclass(frozen=True)
class DepartmentConfig:
    """Normalized configuration for a single department."""

    name: str
    group: str
    folder: str
    talk_room: str = ""

    def to_dict(self) -> dict[str, object]:
        # Never expose the room token to the browser; only whether push is set.
        return {
            "name": self.name,
            "group": self.group,
            "folder": self.folder,
            "talk_configured": bool(self.talk_room),
        }


def _parse_bool_env(value: str | None, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    norm = value.strip().lower()
    if norm in _TRUTHY:
        return True
    if norm in _FALSY:
        return False
    return default


def _sanitize_name(value: str, *, max_len: int | None = None, fallback: str = "") -> str:
    """Sanitize a folder or meeting title into a single safe path segment."""
    cleaned = _FORBIDDEN_NAME_CHARS_RE.sub("", value or "")
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" .")
    if max_len is not None and len(cleaned) > max_len:
        cleaned = cleaned[:max_len].strip().strip(".")
    if not cleaned:
        return fallback
    return cleaned


def _extract_summary(markdown: str, max_chars: int = 400) -> str:
    """Extract a 1-3 line summary from '## 会议概览' or the leading text."""
    text = (markdown or "").strip()
    if not text:
        return ""

    section_match = re.search(
        r"^##\s*会议概览\s*\n(.*?)(?=\n##\s|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    if section_match:
        section_body = section_match.group(1).strip()
        lines = [
            line.strip()
            for line in section_body.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if lines:
            summary = "\n".join(lines[:3])
            if len(summary) > max_chars:
                summary = summary[: max_chars - 3].rstrip() + "..."
            return summary

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    joined = "\n".join(lines[:3]) if lines else text
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip() + "..."
    return joined


def _short_body(raw: bytes | str | None, limit: int = 300) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if len(text) > limit:
        return text[:limit] + "..."
    return text


class NextcloudArchiver:
    """Archive meeting minutes and transcripts to Nextcloud and notify Talk."""

    def __init__(
        self,
        base_url: str | None = None,
        username: str | None = None,
        password: str | None = None,
        departments: dict[str, dict[str, Any]] | str | None = None,
        default_talk_room: str | None = None,
        timeout: int = 30,
        verify_tls: bool = True,
    ) -> None:
        raw_base = base_url if base_url is not None else os.getenv("NEXTCLOUD_BASE_URL", "")
        self.base_url = raw_base.strip().rstrip("/")

        raw_user = (
            username
            if username is not None
            else (os.getenv("NEXTCLOUD_USER") or os.getenv("NEXTCLOUD_ADMIN_USER") or "")
        )
        self.username = raw_user.strip()

        raw_pass = (
            password
            if password is not None
            else (os.getenv("NEXTCLOUD_APP_PASSWORD") or os.getenv("NEXTCLOUD_ADMIN_PASSWORD") or "")
        )
        self.password = raw_pass

        raw_room = (
            default_talk_room
            if default_talk_room is not None
            else os.getenv("NEXTCLOUD_TALK_ROOM", "")
        )
        self.default_talk_room = raw_room.strip()
        self.timeout = timeout

        if verify_tls is False:
            self.verify_tls = False
        else:
            self.verify_tls = _parse_bool_env(os.getenv("NEXTCLOUD_VERIFY_TLS"), True)

        self._ssl_context = None if self.verify_tls else ssl._create_unverified_context()
        # Do not require departments.json when Nextcloud itself is not
        # configured; the feature is simply disabled in that case.
        self._departments = self._load_departments(departments) if self.enabled else {}

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.username and self.password)

    def _load_departments(
        self, departments: dict[str, dict[str, Any]] | str | None
    ) -> dict[str, DepartmentConfig]:
        raw: Any = departments
        if raw is None:
            env_json = os.getenv("NEXTCLOUD_DEPARTMENTS_JSON", "").strip()
            if env_json:
                try:
                    raw = json.loads(env_json)
                except json.JSONDecodeError as exc:
                    raise NextcloudError(f"Invalid NEXTCLOUD_DEPARTMENTS_JSON: {exc}") from exc
            else:
                env_file = os.getenv("NEXTCLOUD_DEPARTMENTS_FILE", "").strip()
                path = Path(env_file) if env_file else Path(_DEFAULT_DEPARTMENTS_FILE)
                if path.exists():
                    try:
                        raw = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as exc:
                        raise NextcloudError(
                            f"Failed to load departments file {path}: {exc}"
                        ) from exc
                elif env_file:
                    raise NextcloudError(f"Departments file not found: {path}")
                else:
                    raw = {}
        elif isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise NextcloudError(f"Invalid departments JSON: {exc}") from exc

        if not isinstance(raw, dict):
            raise NextcloudError("Departments configuration must be a JSON object")

        parsed: dict[str, DepartmentConfig] = {}
        for dept_name, cfg in raw.items():
            if not isinstance(dept_name, str) or not dept_name.strip():
                raise NextcloudError("Department name must be a non-empty string")
            if not isinstance(cfg, dict):
                raise NextcloudError(f"Department '{dept_name}' config must be an object")

            clean_name = dept_name.strip()
            group = str(cfg.get("group") or "").strip()
            if not group:
                raise NextcloudError(f"Department '{clean_name}' is missing required 'group'")

            raw_folder = cfg.get("folder")
            folder_candidate = str(raw_folder) if raw_folder else f"会议纪要-{clean_name}"
            clean_folder = _sanitize_name(folder_candidate, max_len=120)
            if not clean_folder:
                raise NextcloudError(
                    f"Department '{clean_name}' has an invalid folder name after sanitization"
                )

            # Explicit "" means "do not push"; only a missing key falls back
            # to the deployment default. Otherwise a department could leak its
            # minutes into the default/test room.
            if "talk_room" in cfg:
                talk_room = str(cfg.get("talk_room") or "").strip()
            else:
                talk_room = (self.default_talk_room or "").strip()
            parsed[clean_name] = DepartmentConfig(
                name=clean_name,
                group=group,
                folder=clean_folder,
                talk_room=talk_room,
            )

        # Two departments mapping to the same folder would share both groups
        # into one directory and leak minutes across departments.
        seen_folders: dict[str, str] = {}
        for name, cfg in parsed.items():
            if cfg.folder in seen_folders:
                raise NextcloudError(
                    f"Departments '{seen_folders[cfg.folder]}' and '{name}' share folder "
                    f"'{cfg.folder}'; each department needs a unique folder"
                )
            seen_folders[cfg.folder] = name
        return parsed

    def departments(self) -> list[dict[str, str]]:
        return [self._departments[name].to_dict() for name in sorted(self._departments)]

    # ------------------------------------------------------------------ rooms
    def _room_participants(self, token: str) -> list[dict[str, Any]]:
        token_enc = urllib.parse.quote(token, safe="")
        data = self._ocs_request(
            "GET",
            f"/ocs/v2.php/apps/spreed/api/v4/room/{token_enc}/participants",
        )
        participants = data.get("ocs", {}).get("data") or []
        return participants if isinstance(participants, list) else []

    def _room_configs(self) -> list[RoomConfig]:
        """Discover the Talk rooms the bot belongs to and their share targets."""
        if not self.enabled:
            return []
        data = self._ocs_request("GET", "/ocs/v2.php/apps/spreed/api/v4/room")
        rooms = data.get("ocs", {}).get("data") or []
        if not isinstance(rooms, list):
            return []

        parsed: list[RoomConfig] = []
        seen_folders: set[str] = set()
        for item in rooms:
            if not isinstance(item, dict):
                continue
            try:
                room_type = int(item.get("type") or 0)
            except (TypeError, ValueError):
                room_type = 0
            # 1 one-to-one, 4 changelog, 6 note-to-self: not meeting rooms.
            if room_type not in (2, 3):
                continue
            token = str(item.get("token") or "").strip()
            if not token:
                continue

            participants = self._room_participants(token)
            groups = tuple(sorted({
                str(p.get("actorId"))
                for p in participants
                if isinstance(p, dict)
                and p.get("actorType") == "groups"
                and p.get("actorId")
            }))
            users = tuple(sorted({
                str(p.get("actorId"))
                for p in participants
                if isinstance(p, dict)
                and p.get("actorType") == "users"
                and p.get("actorId")
                and str(p.get("actorId")) != self.username
            }))

            # A room with no other participants (only the bot) has nowhere to
            # share to; hide it instead of offering a dead option.
            if not groups and not users:
                continue

            raw_name = str(item.get("name") or item.get("displayName") or "").strip()
            name = raw_name or f"Talk-{token}"
            safe_name = _sanitize_name(name, max_len=80, fallback=f"Talk-{token}")
            folder = safe_name if safe_name.startswith("会议纪要") else f"会议纪要-{safe_name}"
            if folder in seen_folders:
                folder = f"{folder}-{token}"
            seen_folders.add(folder)

            parsed.append(RoomConfig(
                token=token,
                name=name,
                type=room_type,
                groups=groups,
                users=users,
                folder=folder,
            ))
        return sorted(parsed, key=lambda r: r.name.lower())

    def rooms(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._room_configs()]

    def _archive_now(self) -> datetime:
        # The container runs in UTC; meeting dates must be the office's local
        # date (Asia/Shanghai, UTC+8, no DST).
        try:
            tz_offset = float(os.getenv("ARCHIVE_TZ_OFFSET_HOURS", "8"))
            if not (-12.0 <= tz_offset <= 14.0):
                raise ValueError("out of range")
        except ValueError:
            tz_offset = 8.0
        return datetime.now(timezone(timedelta(hours=tz_offset)))

    def _ensure_user_share(self, folder: str, user: str) -> dict[str, Any]:
        share_path = f"/{folder}"
        query = urllib.parse.urlencode({"path": share_path})
        existing = self._ocs_request(
            "GET",
            f"/ocs/v2.php/apps/files_sharing/api/v1/shares?{query}",
        )
        items = existing.get("ocs", {}).get("data") or []
        if isinstance(items, list):
            for item in items:
                if (
                    isinstance(item, dict)
                    and item.get("share_type") == 0
                    and item.get("share_with") == user
                ):
                    share_id = item.get("id")
                    perms = item.get("permissions")
                    updated = False
                    if share_id and perms != 1:
                        self._ocs_request(
                            "PUT",
                            f"/ocs/v2.php/apps/files_sharing/api/v1/shares/{share_id}",
                            form_data={"permissions": 1},
                        )
                        updated = True
                    return {
                        "user": user,
                        "created": False,
                        "updated": updated,
                        "share_id": share_id,
                    }

        created = self._ocs_request(
            "POST",
            "/ocs/v2.php/apps/files_sharing/api/v1/shares",
            form_data={
                "path": share_path,
                "shareType": 0,
                "shareWith": user,
                "permissions": 1,
            },
        )
        data = created.get("ocs", {}).get("data")
        if not isinstance(data, dict) or not data.get("id"):
            raise NextcloudError(
                f"Nextcloud did not return a share id for /{folder} -> user {user}",
                method="POST",
                path="/ocs/v2.php/apps/files_sharing/api/v1/shares",
                status=200,
            )
        return {
            "user": user,
            "created": True,
            "updated": False,
            "share_id": data.get("id"),
        }

    def archive_room(
        self,
        room_token: str,
        markdown: str,
        title: str,
        transcript: str | None = None,
        meta: dict[str, Any] | None = None,
        push_talk: bool = True,
    ) -> dict[str, Any]:
        """Archive to the Talk room's folder and push back to the same room.

        The room is the source of truth: its name selects the folder, its group
        participants (or, for user-only rooms, its users) get a read-only share,
        and the notification goes to the same token.
        """
        room = next((r for r in self._room_configs() if r.token == room_token), None)
        if room is None:
            raise NextcloudError(f"Bot is not a participant of Talk room '{room_token}'")

        now = self._archive_now()
        safe_title = _sanitize_name(title, max_len=60, fallback="meeting")

        self._mkcol(room.folder)
        shares: list[dict[str, Any]] = []
        if room.groups:
            for group in room.groups:
                shares.append(self._ensure_group_share(room.folder, group))
        elif room.users:
            for user in room.users:
                shares.append(self._ensure_user_share(room.folder, user))

        base_dir = f"{now.strftime('%Y-%m-%d')}-{safe_title}"
        meeting_dir = base_dir
        if not self._mkcol(f"{room.folder}/{meeting_dir}"):
            for attempt in range(1, 50):
                candidate = f"{base_dir}-{now.strftime('%H%M%S')}-{attempt}"
                if self._mkcol(f"{room.folder}/{candidate}"):
                    meeting_dir = candidate
                    break
            else:
                raise NextcloudError(
                    f"Could not create a unique meeting folder under /{room.folder}"
                )

        folder_rel = f"{room.folder}/{meeting_dir}"
        files = ["minutes.md"]
        has_transcript = bool(transcript and transcript.strip())
        if has_transcript:
            files.append("transcript.md")
        files.append("meta.json")

        self._put_bytes(
            f"{folder_rel}/minutes.md",
            (markdown or "").encode("utf-8"),
            "text/markdown; charset=utf-8",
        )
        if has_transcript and transcript is not None:
            self._put_bytes(
                f"{folder_rel}/transcript.md",
                transcript.encode("utf-8"),
                "text/markdown; charset=utf-8",
            )

        meta_payload: dict[str, Any] = dict(meta) if meta else {}
        meta_payload.update(
            {
                "title": title,
                "room": room.name,
                "room_token": room.token,
                "groups": list(room.groups),
                "created_at": now.isoformat(),
                "files": files,
            }
        )
        self._put_bytes(
            f"{folder_rel}/meta.json",
            json.dumps(meta_payload, ensure_ascii=False, indent=2).encode("utf-8"),
            "application/json; charset=utf-8",
        )

        url = f"{self.base_url}/index.php/apps/files/?dir=/{urllib.parse.quote(folder_rel)}"

        if push_talk:
            try:
                talk_info = self._post_talk(
                    room=room.token,
                    title=safe_title,
                    department=room.name,
                    markdown=markdown,
                    url=url,
                )
            except Exception as exc:
                logger.warning(
                    "Nextcloud Talk notification failed for room=%s: %s",
                    room.token,
                    exc,
                )
                talk_info = {"ok": False, "room": room.token, "error": str(exc)}
        else:
            talk_info = {"ok": False, "skipped": True, "reason": "push_talk=False"}

        logger.info(
            "Archived meeting '%s' for Talk room '%s' to '/%s' (files=%s, shares=%d)",
            safe_title,
            room.name,
            folder_rel,
            files,
            len(shares),
        )
        return {
            "ok": True,
            "room": room.to_dict(),
            "folder": f"/{folder_rel}",
            "url": url,
            "files": files,
            "shares": shares,
            "talk": talk_info,
        }

    def _auth_header(self) -> str:
        token = base64.b64encode(f"{self.username}:{self.password}".encode("utf-8")).decode("ascii")
        return f"Basic {token}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        expected_statuses: tuple[int, ...] = (200,),
    ) -> tuple[int, bytes]:
        if not self.enabled:
            raise NextcloudError("NextcloudArchiver is not configured (missing URL/user/password)")

        url = f"{self.base_url}{path}"
        req_headers = {"Authorization": self._auth_header()}
        if headers:
            req_headers.update(headers)

        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=self._ssl_context) as resp:
                status = int(resp.status)
                body = resp.read()
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            err_body = _short_body(exc.read())
            if status in expected_statuses:
                return status, err_body.encode("utf-8")
            raise NextcloudError(
                f"Nextcloud {method} {path} failed with HTTP {status}: {err_body}",
                method=method,
                path=path,
                status=status,
                body=err_body,
            ) from exc
        except urllib.error.URLError as exc:
            raise NextcloudError(
                f"Nextcloud {method} {path} network error: {exc.reason}",
                method=method,
                path=path,
                status=None,
                body=str(exc.reason),
            ) from exc
        except OSError as exc:
            raise NextcloudError(
                f"Nextcloud {method} {path} OS error: {exc}",
                method=method,
                path=path,
                status=None,
                body=str(exc),
            ) from exc

        if status not in expected_statuses:
            short = _short_body(body)
            raise NextcloudError(
                f"Nextcloud {method} {path} returned unexpected HTTP {status}: {short}",
                method=method,
                path=path,
                status=status,
                body=short,
            )
        return status, body

    def _dav_path(self, rel_path: str) -> str:
        user_enc = urllib.parse.quote(self.username, safe="")
        rel_clean = rel_path.lstrip("/")
        rel_enc = urllib.parse.quote(rel_clean, safe="/")
        return f"/remote.php/dav/files/{user_enc}/{rel_enc}"

    def _mkcol(self, rel_path: str) -> bool:
        """Create a WebDAV collection. Returns True if created, False if already existed (405)."""
        path = self._dav_path(rel_path)
        status, _ = self._request("MKCOL", path, expected_statuses=(201, 405))
        return status == 201

    def _put_bytes(self, rel_path: str, payload: bytes, content_type: str) -> None:
        path = self._dav_path(rel_path)
        self._request(
            "PUT",
            path,
            data=payload,
            headers={"Content-Type": content_type},
            expected_statuses=(200, 201, 204),
        )

    def _ocs_request(
        self,
        method: str,
        ocs_path: str,
        *,
        form_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sep = "&" if "?" in ocs_path else "?"
        full_path = f"{ocs_path}{sep}format=json"
        headers = {
            "OCS-APIRequest": "true",
            "Accept": "application/json",
        }
        body_bytes: bytes | None = None
        if form_data is not None:
            body_bytes = urllib.parse.urlencode(form_data).encode("utf-8")
            headers["Content-Type"] = "application/x-www-form-urlencoded"

        status, raw = self._request(
            method,
            full_path,
            data=body_bytes,
            headers=headers,
            expected_statuses=(200, 201),
        )
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise NextcloudError(
                f"Nextcloud {method} {ocs_path} returned invalid JSON: {_short_body(raw)}",
                method=method,
                path=ocs_path,
                status=status,
                body=_short_body(raw),
            ) from exc

        ocs = payload.get("ocs") if isinstance(payload, dict) else None
        if not isinstance(ocs, dict):
            raise NextcloudError(
                f"Nextcloud {method} {ocs_path} returned a non-OCS JSON envelope",
                method=method,
                path=ocs_path,
                status=status,
                body=_short_body(raw),
            )
        meta = ocs.get("meta")
        if not isinstance(meta, dict):
            raise NextcloudError(
                f"Nextcloud {method} {ocs_path} is missing ocs.meta",
                method=method,
                path=ocs_path,
                status=status,
                body=_short_body(raw),
            )
        ocs_status = meta.get("statuscode")
        if ocs_status is None:
            raise NextcloudError(
                f"Nextcloud {method} {ocs_path} is missing ocs.meta.statuscode",
                method=method,
                path=ocs_path,
                status=status,
                body=_short_body(raw),
            )
        try:
            ocs_code = int(ocs_status)
        except (TypeError, ValueError):
            ocs_code = -1
        if ocs_code not in (100, 200, 201):
            msg = meta.get("message") or meta.get("status") or "OCS error"
            raise NextcloudError(
                f"Nextcloud OCS {method} {ocs_path} error {ocs_status}: {msg}",
                method=method,
                path=ocs_path,
                status=ocs_code,
                body=str(msg),
            )
        return payload

    def _ensure_group_share(self, folder: str, group: str) -> dict[str, Any]:
        share_path = f"/{folder}"
        query = urllib.parse.urlencode({"path": share_path})
        existing = self._ocs_request(
            "GET",
            f"/ocs/v2.php/apps/files_sharing/api/v1/shares?{query}",
        )
        items = existing.get("ocs", {}).get("data") or []
        if isinstance(items, list):
            for item in items:
                if (
                    isinstance(item, dict)
                    and item.get("share_type") == 1
                    and item.get("share_with") == group
                ):
                    share_id = item.get("id")
                    perms = item.get("permissions")
                    updated = False
                    # A manually created share might be read-write. Minutes are
                    # read-only for the department: downgrade it in place.
                    if share_id and perms != 1:
                        self._ocs_request(
                            "PUT",
                            f"/ocs/v2.php/apps/files_sharing/api/v1/shares/{share_id}",
                            form_data={"permissions": 1},
                        )
                        updated = True
                    return {
                        "group": group,
                        "created": False,
                        "updated": updated,
                        "share_id": share_id,
                    }

        try:
            created = self._ocs_request(
                "POST",
                "/ocs/v2.php/apps/files_sharing/api/v1/shares",
                form_data={
                    "path": share_path,
                    "shareType": 1,
                    "shareWith": group,
                    "permissions": 1,
                },
            )
        except NextcloudError as exc:
            # Two concurrent first-archives can both see an empty share list
            # and race to create the same group share. Nextcloud rejects the
            # loser with 403/409; re-read and reuse the winner.
            if exc.status not in (403, 409):
                raise
            again = self._ocs_request(
                "GET",
                f"/ocs/v2.php/apps/files_sharing/api/v1/shares?{query}",
            )
            for item in again.get("ocs", {}).get("data") or []:
                if (
                    isinstance(item, dict)
                    and item.get("share_type") == 1
                    and item.get("share_with") == group
                ):
                    return {
                        "group": group,
                        "created": False,
                        "updated": False,
                        "share_id": item.get("id"),
                    }
            raise

        data = created.get("ocs", {}).get("data")
        if not isinstance(data, dict) or not data.get("id"):
            raise NextcloudError(
                f"Nextcloud did not return a share id for /{folder} -> {group}",
                method="POST",
                path="/ocs/v2.php/apps/files_sharing/api/v1/shares",
                status=200,
            )
        return {
            "group": group,
            "created": True,
            "share_id": data.get("id"),
        }

    def _post_talk(
        self,
        *,
        room: str,
        title: str,
        department: str,
        markdown: str,
        url: str,
    ) -> dict[str, Any]:
        summary = _extract_summary(markdown)
        lines = [f"**{title}** (`{department}`)"]
        if summary:
            lines.append(summary)
        lines.append(f"[在 Nextcloud 中查看]({url})")
        message = "\n\n".join(lines)

        room_enc = urllib.parse.quote(room, safe="")
        resp = self._ocs_request(
            "POST",
            f"/ocs/v2.php/apps/spreed/api/v1/chat/{room_enc}",
            form_data={"message": message},
        )
        data = resp.get("ocs", {}).get("data")
        if not isinstance(data, dict) or data.get("id") is None:
            raise NextcloudError(
                f"Talk room {room} accepted the request but returned no message id",
                method="POST",
                path=f"/ocs/v2.php/apps/spreed/api/v1/chat/{room}",
                status=200,
            )
        return {"ok": True, "room": room, "message_id": data.get("id")}

    def archive(
        self,
        markdown: str,
        title: str,
        department: str,
        transcript: str | None = None,
        meta: dict[str, Any] | None = None,
        push_talk: bool = True,
    ) -> dict[str, Any]:
        if department not in self._departments:
            raise NextcloudError(f"Unknown department: '{department}'")

        dept_cfg = self._departments[department]
        # The container runs in UTC; meeting dates must be the office's local
        # date (Asia/Shanghai, UTC+8, no DST). Using UTC here put a 00:30
        # meeting on the previous day.
        try:
            tz_offset = float(os.getenv("ARCHIVE_TZ_OFFSET_HOURS", "8"))
            if not (-12.0 <= tz_offset <= 14.0):
                raise ValueError("out of range")
        except ValueError:
            tz_offset = 8.0
        now = datetime.now(timezone(timedelta(hours=tz_offset)))
        date_prefix = now.strftime("%Y-%m-%d")
        safe_title = _sanitize_name(title, max_len=60, fallback="meeting")

        # 1. Ensure department folder exists and is shared read-only to group.
        self._mkcol(dept_cfg.folder)
        share_info = self._ensure_group_share(dept_cfg.folder, dept_cfg.group)

        # 2. Create unique meeting subfolder. Never PUT into a directory that
        # already exists: two same-title archives would overwrite each other.
        base_dir = f"{date_prefix}-{safe_title}"
        meeting_dir = base_dir
        if not self._mkcol(f"{dept_cfg.folder}/{meeting_dir}"):
            for attempt in range(1, 50):
                candidate = f"{base_dir}-{now.strftime('%H%M%S')}-{attempt}"
                if self._mkcol(f"{dept_cfg.folder}/{candidate}"):
                    meeting_dir = candidate
                    break
            else:
                raise NextcloudError(
                    f"Could not create a unique meeting folder under /{dept_cfg.folder}"
                )

        folder_rel = f"{dept_cfg.folder}/{meeting_dir}"

        # 3. Upload minutes.md, optional transcript.md, and meta.json.
        files = ["minutes.md"]
        has_transcript = bool(transcript and transcript.strip())
        if has_transcript:
            files.append("transcript.md")
        files.append("meta.json")

        self._put_bytes(
            f"{folder_rel}/minutes.md",
            (markdown or "").encode("utf-8"),
            "text/markdown; charset=utf-8",
        )
        if has_transcript and transcript is not None:
            self._put_bytes(
                f"{folder_rel}/transcript.md",
                transcript.encode("utf-8"),
                "text/markdown; charset=utf-8",
            )

        meta_payload: dict[str, Any] = dict(meta) if meta else {}
        meta_payload.update(
            {
                "title": title,
                "department": department,
                "created_at": now.isoformat(),
                "files": files,
            }
        )
        self._put_bytes(
            f"{folder_rel}/meta.json",
            json.dumps(meta_payload, ensure_ascii=False, indent=2).encode("utf-8"),
            "application/json; charset=utf-8",
        )

        # 4. Build share-friendly Nextcloud Files URL.
        url = f"{self.base_url}/index.php/apps/files/?dir=/{urllib.parse.quote(folder_rel)}"

        # 5. Optionally push notification to Nextcloud Talk (failures never fail archive).
        if push_talk and dept_cfg.talk_room:
            try:
                talk_info = self._post_talk(
                    room=dept_cfg.talk_room,
                    title=safe_title,
                    department=department,
                    markdown=markdown,
                    url=url,
                )
            except Exception as exc:
                logger.warning(
                    "Nextcloud Talk notification failed for department=%s room=%s: %s",
                    department,
                    dept_cfg.talk_room,
                    exc,
                )
                talk_info = {"ok": False, "room": dept_cfg.talk_room, "error": str(exc)}
        else:
            reason = "push_talk=False" if not push_talk else "no_talk_room"
            talk_info = {"ok": False, "skipped": True, "reason": reason}

        logger.info(
            "Archived meeting '%s' for department '%s' to '/%s' (files=%s)",
            safe_title,
            department,
            folder_rel,
            files,
        )
        return {
            "ok": True,
            "department": department,
            "folder": f"/{folder_rel}",
            "url": url,
            "files": files,
            "share": share_info,
            "talk": talk_info,
        }
