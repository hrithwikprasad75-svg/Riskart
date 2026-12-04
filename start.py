"""Process launcher for Render and Docker without shell-quoting issues."""
import os
import sys


def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else "api"
    if target == "api":
        port = os.environ.get("PORT", "8000")
        os.execv(
            sys.executable,
            [sys.executable, "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", port],
        )
    if target == "dashboard":
        port = os.environ.get("PORT", "8501")
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "dashboard.py",
                "--server.port",
                port,
                "--server.address",
                "0.0.0.0",
                "--server.headless",
                "true",
            ],
        )
    raise SystemExit(f"Unknown target: {target!r} (expected 'api' or 'dashboard')")


if __name__ == "__main__":
    main()
