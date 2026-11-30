"""A checked archive can reopen without decoding old payloads; a stale one catches up atomically."""

import sqlite3

import pytest

from optchat import identity
from optchat.config import Settings
from optchat.store import Store
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope


SESSION = "resume-checkpoint"
SETTINGS = Settings(compression_policy="on_demand")


def test_reopen_uses_checkpoint_but_in_place_edit_reconciles(tmp_path, monkeypatch):
    root = tmp_path / "memory"
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        db.sessions.create(NewSession(session_id=SESSION, source="desktop"))
        db.messages.append(
            SESSION, NewMessage(role="user", content="remember the old wording")
        )
        store = Store(root, SESSION, 128_000, SETTINGS)
        try:
            store.sync_hermes(tmp_path, SESSION)
            original = store.search("old wording")[0]["id"]
        finally:
            store.close()

        open_snapshot = identity.connect_snapshot

        def no_raw_payload(path):
            con = open_snapshot(path)
            con.set_authorizer(
                lambda op, table, column, *_: (
                    sqlite3.SQLITE_DENY
                    if op == sqlite3.SQLITE_READ
                    and table == "messages"
                    and column == "content"
                    else sqlite3.SQLITE_OK
                )
            )
            return con

        with monkeypatch.context() as patch:
            patch.setattr(identity, "connect_snapshot", no_raw_payload)
            store = Store(root, SESSION, 128_000, SETTINGS)
            try:
                store.sync_hermes(tmp_path, SESSION)
                assert store.search("old wording")[0]["id"] == original
            finally:
                store.close()

        with sqlite3.connect(tmp_path / "state.db") as raw:
            raw.execute(
                "UPDATE messages SET content=? WHERE session_id=?",
                ("remember corrected wording", SESSION),
            )
        store = Store(root, SESSION, 128_000, SETTINGS)
        try:
            store.sync_hermes(tmp_path, SESSION)
            assert not store.search("old wording")
            assert store.search("corrected wording")
            assert "old wording" in store.zoom(original, 1)["text"]
        finally:
            store.close()


def test_catchup_uses_new_rows_and_keeps_old_archive_addresses(tmp_path, monkeypatch):
    root = tmp_path / "memory"
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        db.sessions.create(NewSession(session_id=SESSION, source="desktop"))
        db.messages.append(
            SESSION, NewMessage(role="user", content="earlier long message")
        )
        with_store = Store(root, SESSION, 128_000, SETTINGS)
        try:
            with_store.sync_hermes(tmp_path, SESSION)
            original = with_store.search("earlier long")[0]["id"]
        finally:
            with_store.close()

        db.messages.append(SESSION, NewMessage(role="assistant", content="new detail"))
        components = identity.components

        def suffix_only(row):
            if row["content"] == "earlier long message":
                pytest.fail("An append-only catch-up decoded an older message")
            return components(row)

        monkeypatch.setattr(identity, "components", suffix_only)
        with_store = Store(root, SESSION, 128_000, SETTINGS)
        try:
            with_store.sync_hermes(tmp_path, SESSION)
            assert "earlier long message" in with_store.zoom(original, 1)["text"]
            assert with_store.search("new detail")
        finally:
            with_store.close()


def test_cancelled_catchup_does_not_replace_the_existing_projection(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        db.sessions.create(NewSession(session_id=SESSION, source="desktop"))
        db.messages.append(SESSION, NewMessage(role="user", content="original record"))
        store = Store(tmp_path / "memory", SESSION, 128_000, SETTINGS)
        try:
            store.sync_hermes(tmp_path, SESSION)
            original = store.search("original record")[0]["id"]
            db.messages.append_batch(
                SESSION,
                [
                    NewMessage(role="assistant", content=f"catchup-{i}")
                    for i in range(130)
                ],
            )
            batches = []
            with pytest.raises(RuntimeError, match="cancelled"):
                store.sync_hermes(
                    tmp_path,
                    SESSION,
                    progress=batches.append,
                    cancelled=lambda: bool(batches),
                )
            assert store.search("original record")[0]["id"] == original
            assert not store.search("catchup-")
            store.sync_hermes(tmp_path, SESSION)
            assert store.search("catchup-129")
        finally:
            store.close()
