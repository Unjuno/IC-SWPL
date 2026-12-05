from datetime import datetime, timedelta, timezone

import pytest

from src.confirmation_approval import verify_confirmation_approval
from src.data import digest, write_json


def valid_record(plan):
    return {"schema":1,"status":"approved","approval_reference":"review-123",
            "plan_sha256":digest(plan),
            "approved_at_utc":datetime.now(timezone.utc).isoformat()}


def test_confirmation_approval_accepts_exact_plan(tmp_path):
    plan={"model":"fixture","budget":{"max_hours":1}}
    path=tmp_path/"approval.json"
    write_json(path,valid_record(plan))
    result=verify_confirmation_approval(path,expected_plan=plan)
    assert result["plan_sha256"]==digest(plan)
    assert result["approval_reference"]=="review-123"


@pytest.mark.parametrize("change,message",[
    ({"status":"NOT_APPROVED"},"not explicitly approved"),
    ({"plan_sha256":"0"*64},"exact current confirmation plan SHA"),
    ({"approved_at_utc":""},"timestamp is required"),
    ({"approved_at_utc":datetime.now(timezone.utc).replace(year=2099).isoformat()},"future"),
    ({"approved_at_utc":"2026-01-01T12:00:00"},"include UTC timezone"),
    ({"approval_reference":" "},"reference is missing"),
])
def test_confirmation_approval_rejects_invalid_attestation(tmp_path,change,message):
    plan={"fixed":True}
    record=valid_record(plan)
    record.update(change)
    path=tmp_path/"approval.json"
    write_json(path,record)
    with pytest.raises(ValueError,match=message):
        verify_confirmation_approval(path,expected_plan=plan)


def test_confirmation_approval_requires_existing_file(tmp_path):
    with pytest.raises(ValueError,match="file is required"):
        verify_confirmation_approval(tmp_path/"missing.json",expected_plan={})
