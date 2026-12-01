from types import SimpleNamespace

from ui import app as ui_app


def test_remove_pending_confirmation_removes_stale_summary(monkeypatch):
    session_state = SimpleNamespace(
        pending_confirmation_index=1,
        messages=[
            {"role": "user", "content": "Apply for 3 days sick leave"},
            {"role": "assistant", "content": "Please confirm sick leave for 3 days"},
        ],
        get=lambda key: 1 if key == "pending_confirmation_index" else None,
    )
    monkeypatch.setattr(
        ui_app,
        "st",
        SimpleNamespace(session_state=session_state),
    )

    ui_app._remove_pending_confirmation()

    assert session_state.messages == [
        {"role": "user", "content": "Apply for 3 days sick leave"}
    ]
    assert session_state.pending_confirmation_index is None
