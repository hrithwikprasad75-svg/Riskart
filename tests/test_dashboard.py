"""Smoke tests for the Streamlit UI using Streamlit's AppTest harness."""
import os

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

from database import SessionLocal  # noqa: E402
from security import create_user  # noqa: E402

DASH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dashboard.py")


def _make(role_email, role):
    with SessionLocal() as db:
        create_user(db, name="Seed Admin", email="seed@x.com", password="Passw0rd!x")  # first user -> admin
        u = create_user(db, name=role, email=role_email, password="Passw0rd!x", role=role)
        return u.id


def test_login_screen_blocks_anonymous():
    at = AppTest.from_file(DASH, default_timeout=60).run()
    assert not at.exception
    assert any("sign in" in c.value.lower() for c in at.caption)
    assert len(at.tabs) == 2  # only Sign in / Register


def test_wrong_password_rejected():
    _make("m@x.com", "manager")
    at = AppTest.from_file(DASH, default_timeout=60).run()
    at.text_input[0].set_value("m@x.com")
    at.text_input[1].set_value("wrong-pass1")
    at.button[0].click().run()
    assert any("Incorrect" in e.value for e in at.error)


@pytest.mark.parametrize("role,n_tabs,locked_msg", [
    ("analyst", 6, "read-only"),
    ("manager", 6, None),
    ("admin", 7, None),
])
def test_role_based_ui(role, n_tabs, locked_msg):
    uid = _make(f"{role}@x.com", role)
    at = AppTest.from_file(DASH, default_timeout=60)
    at.session_state["user_id"] = uid
    at.run()
    assert not at.exception, at.exception
    assert len(at.tabs) == n_tabs
    infos = " ".join(i.value for i in at.info)
    if locked_msg:
        assert locked_msg in infos
    else:
        assert "read-only" not in infos


def test_manager_can_ingest_and_edit_via_ui():
    from services import query_transactions
    uid = _make("mgr@x.com", "manager")
    at = AppTest.from_file(DASH, default_timeout=60)
    at.session_state["user_id"] = uid
    at.run()
    submit = next(b for b in at.button if "Store Real-Time Transaction" in b.label)
    submit.click().run()
    assert not at.exception, at.exception
    assert any("Stored Transaction" in s.value for s in at.success)
    with SessionLocal() as db:
        total, rows = query_transactions(db)
        assert total == 1 and rows[0].created_by == uid
    # edit through the explorer
    at.run()
    upd = next(b for b in at.button if "Update Transaction" in b.label)
    upd.click().run()
    assert not at.exception, at.exception
    assert any("Updated #" in s.value for s in at.success)
