"""Validation of a researcher approval attestation for one exact confirm plan."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .data import digest


APPROVAL_SCHEMA=1
APPROVAL_FIELDS={"schema","status","approval_reference","plan_sha256","approved_at_utc"}


def verify_confirmation_approval(path, *, expected_plan):
    """Require an explicit, timestamped researcher attestation for this full plan."""
    if not path:
        raise ValueError("researcher confirmation approval file is required before test access")
    path=Path(path)
    if not path.is_file():
        raise ValueError("researcher confirmation approval file is required before test access")
    try:
        record=json.loads(path.read_text(encoding="utf-8"))
    except (OSError,UnicodeError,json.JSONDecodeError) as exc:
        raise ValueError("confirmation approval file is unreadable or invalid JSON") from exc
    if not isinstance(record,dict) or set(record)!=APPROVAL_FIELDS:
        raise ValueError("confirmation approval file fields do not match the schema")
    if type(record.get("schema")) is not int or record["schema"]!=APPROVAL_SCHEMA:
        raise ValueError("unsupported confirmation approval schema")
    if record.get("status")!="approved":
        raise ValueError("confirmation approval is not explicitly approved")
    reference=record.get("approval_reference")
    if not isinstance(reference,str) or not reference.strip() or len(reference)>200:
        raise ValueError("confirmation approval reference is missing or malformed")
    expected_sha=digest(expected_plan)
    if (not isinstance(record.get("plan_sha256"),str)
            or not re.fullmatch(r"[0-9a-f]{64}",record["plan_sha256"])
            or record["plan_sha256"]!=expected_sha):
        raise ValueError("researcher approval does not attest to the exact current confirmation plan SHA")
    timestamp=record.get("approved_at_utc")
    if not isinstance(timestamp,str) or not timestamp.strip():
        raise ValueError("confirmation approval timestamp is required")
    try:
        parsed=datetime.fromisoformat(timestamp.replace("Z","+00:00"))
    except ValueError as exc:
        raise ValueError("confirmation approval timestamp must be ISO-8601 UTC") from exc
    if parsed.tzinfo is None or parsed.utcoffset()!=timezone.utc.utcoffset(parsed):
        raise ValueError("confirmation approval timestamp must include UTC timezone")
    if parsed.timestamp()>datetime.now(timezone.utc).timestamp()+5:
        raise ValueError("confirmation approval timestamp is in the future")
    return {"approval_reference":reference.strip(),"plan_sha256":expected_sha,
            "approved_at_utc":parsed.astimezone(timezone.utc).isoformat()}
