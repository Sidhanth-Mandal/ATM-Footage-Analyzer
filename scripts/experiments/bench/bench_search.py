"""Exercise the appearance API (search, people, alerts) against the data_bench sandbox via FastAPI TestClient.

Usage: python scripts/experiments/bench/bench_search.py "blue shirt" "backpack" ...
"""

from __future__ import annotations

import os
import secrets
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SANDBOX = ROOT / "data_bench"
os.environ["ATMCCTV_CONFIG"] = str(SANDBOX / "bench.yaml")
os.environ.setdefault("ATMCCTV_SECRET", secrets.token_hex(24))
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402
from sqlmodel import select  # noqa: E402

from atmcctv.api.auth import hash_password  # noqa: E402
from atmcctv.api.main import app  # noqa: E402
from atmcctv.db.models import Case, User  # noqa: E402
from atmcctv.db.session import init_db, write_session  # noqa: E402

init_db()
pw = "bench-" + secrets.token_hex(4)
with write_session() as s:
    u = s.exec(select(User).where(User.username == "bench")).first()
    if not u:
        u = User(username="bench", password_hash=hash_password(pw), role="admin")
        s.add(u)
    else:
        u.password_hash = hash_password(pw)
    case_ids = [c.id for c in s.exec(select(Case)).all()]

with TestClient(app) as c:
    tok = c.post("/api/auth/login", json={"username": "bench", "password": pw}).json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}
    for q in sys.argv[1:] or ["blue shirt", "backpack", "white t-shirt blue jeans", "man with glasses"]:
        t = time.perf_counter()
        r = c.post("/api/appearance/search", json={"query": q, "top_k": 8}, headers=h)
        el = (time.perf_counter() - t) * 1000
        if r.status_code != 200:
            print(q, r.status_code, r.text[:300])
            continue
        d = r.json()
        print(
            f"\n'{q}' -> {len(d['hits'])} hits of {d['searched']} ({d['took_ms']} ms server, {el:.0f} ms total) "
            f"parsed={d['parsed']}"
        )
        for x in d["hits"]:
            p = x["parts"]
            print(
                f"  {x['score']:.3f} #{x['track_no']:<3} vis={p.get('visual')} cos={p.get('visual_cosine')} "
                f"col={p.get('colour')} gar={p.get('garment')} it={p.get('items')} kw={p.get('keyword')} "
                f"| {x['matched']} | {(x['summary'] or '')[:90]}"
            )
    for cid in case_ids[-1:]:
        al = c.get(f"/api/cases/{cid}/alerts", headers=h).json()
        print(f"\nalerts for case {cid}: {[(a['clip_name'][:20], a['risk_level'], a['risk_score']) for a in al]}")
        if al:
            img = c.get(al[0]["snapshots"][0]["url"].replace("/media", "/api/media"), headers=h)
            print("snapshot fetch:", img.status_code, img.headers.get("content-type"), len(img.content))
