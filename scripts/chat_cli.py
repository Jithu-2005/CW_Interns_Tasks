"""Terminal chat for quick manual testing (no HTTP):  python -m scripts.chat_cli [session_id]"""
import sys
import uuid

from app import observability
from app.config import Settings
from app.container import build_container
from app.logging_setup import setup_logging

if __name__ == "__main__":
    settings = Settings.from_env()
    setup_logging("WARNING")
    container = build_container(settings)
    orch = container.orchestrator
    sid = sys.argv[1] if len(sys.argv) > 1 else uuid.uuid4().hex
    print(f"session={sid}  (Ctrl-C to quit)")
    try:
        while True:
            print("\nbot>", orch.handle_turn(sid, input("you> ")).reply)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        observability.flush()
        container.close()
