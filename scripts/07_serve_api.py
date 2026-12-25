"""Task 7: Launch the FastAPI phishing detection inference service."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uvicorn

from phishing.config import load_config


def main():
    cfg = load_config()
    dcfg = cfg.get("deployment", {})
    p = argparse.ArgumentParser(description="Serve Phishing Detection FastAPI app")
    p.add_argument("--host", default=dcfg.get("host", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(dcfg.get("port", 8000)))
    p.add_argument("--scheduler", default=os.getenv("DASK_SCHEDULER_ADDRESS") or dcfg.get("dask_scheduler"))
    args = p.parse_args()

    if args.scheduler:
        os.environ["DASK_SCHEDULER_ADDRESS"] = args.scheduler

    display_host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"[api] dashboard: http://{display_host}:{args.port}/dashboard", flush=True)
    print(f"[api] docs:      http://{display_host}:{args.port}/docs", flush=True)

    uvicorn.run(
        "phishing.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
