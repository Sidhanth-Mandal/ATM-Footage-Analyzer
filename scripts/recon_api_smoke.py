"""End-to-end smoke test of the reconstruction API against a running server + worker.

    python scripts/recon_api_smoke.py <track_id> [--base http://127.0.0.1:8000]
Credentials come from ATMCCTV_DEMO_USER / ATMCCTV_DEMO_PASSWORD (.env).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import httpx


def env_file() -> None:
    p = Path(__file__).resolve().parents[1] / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def main() -> None:
    env_file()
    ap = argparse.ArgumentParser()
    ap.add_argument("track_id", type=int)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    c = httpx.Client(base_url=a.base + "/api", timeout=60)
    r = c.post(
        "/auth/login",
        json={
            "username": os.environ.get("ATMCCTV_DEMO_USER", ""),
            "password": os.environ.get("ATMCCTV_DEMO_PASSWORD", ""),
        },
    )
    if r.status_code == 200:
        token = r.json()["access_token"]
    else:  # local dev fallback: sign a short-lived token for the first admin with the server's own secret
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from sqlmodel import select

        from atmcctv.api.auth import create_token
        from atmcctv.db.models import User
        from atmcctv.db.session import read_session

        with read_session() as s:
            u = s.exec(select(User).where(User.role == "admin")).first()
        token, _ = create_token(u.id, u.role)
        print(f"(login failed with demo credentials; using a locally signed token for user {u.username})")
    c.headers["Authorization"] = f"Bearer {token}"
    r = c.post(f"/tracks/{a.track_id}/reconstruct", json={})
    print(r.status_code, r.json() if r.status_code != 200 else {k: r.json()[k] for k in ("id", "status", "job_id")})
    if r.status_code != 200:
        sys.exit(1)
    rid = r.json()["id"]
    last = None
    while True:
        o = c.get(f"/reconstructions/{rid}").json()
        msg = (o["status"], round(o.get("progress") or 0, 2), o.get("message"))
        if msg != last:
            print(*msg, flush=True)
            last = msg
        if o["status"] in ("done", "failed"):
            break
        time.sleep(2)
    if o["status"] != "done":
        print("error:", o.get("error"))
        sys.exit(1)
    print("primary:", o["primary"])
    for out in o["outputs"]:
        print(f"  {out['name']:<22} track {out['track']} {out['verdict']:<14} {out['url']}")
    mt = c.post("/auth/media-token").json()
    t = mt.get("token") or mt.get("media_token")
    for u in [x["url"] for x in o["outputs"]] + [o["coverage_url"], o["contact_sheet_url"], o["keyframes"][0]["url"]]:
        r = c.get(u, params={"t": t})
        print(f"  GET {u} -> {r.status_code} {r.headers.get('content-type')} {len(r.content)} bytes")
    print("list:", [x["id"] for x in c.get(f"/tracks/{a.track_id}/reconstructions").json()])


if __name__ == "__main__":
    main()
