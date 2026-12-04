"""Speaker → real person mapping, keyed on Nextcloud accounts.

Blind diarisation can only say `Speaker 1..N`; a meeting's value depends on turning
those labels into colleagues. Rather than guessing, a human points each cluster at a
Nextcloud account once. Three things then happen:

* the transcript is rewritten with real display names;
* the mapping is remembered for that meeting;
* the speaker's audio from this meeting becomes a **voiceprint sample**, so the same
  person is recognised automatically next time.

Account names are resolved from Nextcloud (OCS provisioning API) when credentials are
configured, otherwise the caller-supplied display name is used. Nothing is invented.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Person:
    email: str
    user_id: str
    display_name: str
    source: str = "caller"      # "nextcloud" | "caller"


class NextcloudResolver:
    """Minimal OCS client: resolve an email or user id to a display name."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        timeout: float = 10.0,
        verify_tls: bool = True,
    ) -> None:
        self.base_url = (base_url or os.environ.get("NEXTCLOUD_BASE_URL") or "").rstrip("/")
        self.username = username or os.environ.get("NEXTCLOUD_ADMIN_USER") or ""
        self.password = password or os.environ.get("NEXTCLOUD_ADMIN_PASSWORD") or ""
        self.timeout = timeout
        self.ctx = None if verify_tls else ssl._create_unverified_context()

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.username and self.password)

    def _get(self, path: str) -> Optional[dict]:
        if not self.enabled:
            return None
        url = f"{self.base_url}/ocs/v2.php{path}?format=json"
        auth = base64.b64encode(f"{self.username}:{self.password}".encode()).decode()
        req = urllib.request.Request(
            url,
            headers={"OCS-APIRequest": "true", "Authorization": f"Basic {auth}",
                     "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=self.ctx) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            logger.warning("Nextcloud lookup %s -> HTTP %s", path, exc.code)
            return None
        except Exception as exc:
            logger.warning("Nextcloud lookup %s failed: %s", path, exc)
            return None

    def find_by_email(self, email: str) -> Optional[Person]:
        """Search users and match on email; falls back to the local part as user id."""
        data = self._get("/cloud/users")
        if data:
            users = (((data.get("ocs") or {}).get("data") or {}).get("users") or [])
            for uid in users:
                if str(uid).lower() == email.split("@")[0].lower():
                    person = self.by_user_id(str(uid))
                    if person:
                        return person
        guess = email.split("@")[0]
        return self.by_user_id(guess)

    def by_user_id(self, user_id: str) -> Optional[Person]:
        data = self._get(f"/cloud/users/{urllib.parse.quote(user_id)}")
        if not data:
            return None
        info = (((data.get("ocs") or {}).get("data") or {}))
        if not info:
            return None
        name = info.get("displayname") or info.get("display-name") or user_id
        mail = info.get("email") or ""
        return Person(email=mail or f"{user_id}@nextcloud", user_id=user_id,
                      display_name=str(name), source="nextcloud")


class SpeakerIdentityStore:
    """Persistent speaker→person assignments plus a directory of known people."""

    def __init__(self, path: str | Path, resolver: Optional[NextcloudResolver] = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.resolver = resolver or NextcloudResolver()
        self._people: Dict[str, dict] = {}
        self._assignments: Dict[str, Dict[str, str]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._people = data.get("people", {})
            self._assignments = data.get("assignments", {})
        except Exception as exc:
            logger.warning("Failed to load identity store %s: %s", self.path, exc)

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"people": self._people, "assignments": self._assignments},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # ------------------------------------------------------------------ people
    def resolve_person(self, email: str, display_name: Optional[str] = None) -> Person:
        """Resolve an account to a person, preferring Nextcloud over caller input."""
        email = email.strip()
        if not email:
            raise ValueError("email must not be empty")

        cached = self._people.get(email)
        person = None
        if self.resolver.enabled:
            person = self.resolver.find_by_email(email)
        if person is None:
            if not display_name and cached:
                display_name = cached.get("display_name")
            if not display_name:
                display_name = email.split("@")[0]
            person = Person(email=email, user_id=email.split("@")[0],
                            display_name=display_name, source="caller")

        self._people[email] = {
            "email": person.email,
            "user_id": person.user_id,
            "display_name": person.display_name,
            "source": person.source,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        self._save()
        return person

    def list_people(self) -> List[dict]:
        return sorted(self._people.values(), key=lambda p: p["display_name"])

    # ------------------------------------------------------------- assignments
    def assign(self, meeting_id: str, speaker_label: str, email: str,
               display_name: Optional[str] = None) -> dict:
        person = self.resolve_person(email, display_name)
        self._assignments.setdefault(meeting_id, {})[speaker_label] = person.email
        self._save()
        return {
            "meeting_id": meeting_id,
            "speaker_label": speaker_label,
            "email": person.email,
            "display_name": person.display_name,
            "source": person.source,
        }

    def assignments(self, meeting_id: str) -> Dict[str, str]:
        return dict(self._assignments.get(meeting_id, {}))

    def display_name_of(self, email: str) -> str:
        cached = self._people.get(email)
        if cached:
            return cached["display_name"]
        return email.split("@")[0]


def apply_assignments(turns: List[dict], assignments: Dict[str, str],
                      store: SpeakerIdentityStore) -> tuple[List[dict], Dict[str, int]]:
    """Rewrite `speaker_label` on every turn using the assignment map.

    Returns the rewritten turns and a per-speaker count so the caller can tell the
    user how many turns were relabelled (and spot an assignment that matched nothing).
    """
    counts: Dict[str, int] = {}
    out: List[dict] = []
    for t in turns:
        rec = dict(t)
        original = rec.get("speaker")
        email = assignments.get(original) or assignments.get(rec.get("speaker_label"))
        if email:
            name = store.display_name_of(email)
            rec["speaker_label"] = name
            rec["speaker_email"] = email
            counts[original] = counts.get(original, 0) + 1
        out.append(rec)
    return out, counts
