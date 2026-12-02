"""Start the server:   python -m shopdesk.api      (127.0.0.1:8000 unless SHOPDESK_API_HOST / SHOPDESK_API_PORT say otherwise)"""
import os
import sys


def main():
    import uvicorn

    from shopdesk.api import Settings, create_app
    try:
        settings = Settings.from_env()
    except ValueError as exc:
        sys.exit(f"Cannot start: {exc}")
    host, port = os.environ.get("SHOPDESK_API_HOST", "127.0.0.1"), int(os.environ.get("SHOPDESK_API_PORT", "8000"))
    print(f"ShopDesk API on http://{host}:{port}  (docs at /docs)")
    uvicorn.run(create_app(settings), host=host, port=port, workers=1)       # one process: see the note at the top of app.py


if __name__ == "__main__":
    main()
