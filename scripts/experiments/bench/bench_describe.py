"""Benchmark the appearance stage on one clip: coarse pass -> keyframes -> SigLIP 2 -> Qwen3-VL profiles.

Usage: python scripts/experiments/bench/bench_describe.py <video> [--parallel N] [--ctx N] [--max-tracks N]
Writes crops + results to data/tmp/bench_describe/<clip stem>/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from atmcctv.appearance import profile as P  # noqa: E402
from atmcctv.appearance import vocab as V  # noqa: E402
from atmcctv.appearance.siglip import SigLIP, mean_unit  # noqa: E402
from atmcctv.core.bodycap import pick_keyframes, visibility_and_upper  # noqa: E402
from atmcctv.core.persons import coarse_pass  # noqa: E402
from atmcctv.core.registry import ModelRegistry  # noqa: E402
from atmcctv.media.probe import FrameSource  # noqa: E402
from atmcctv.settings import load_config  # noqa: E402
from atmcctv.vlm.client import VLM, VLMConfig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--parallel", type=int, default=2)
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--max-tracks", type=int, default=0)
ap.add_argument("--cam", default="lobby")
a = ap.parse_args()

cfg = load_config()
reg = ModelRegistry(cfg)
out = ROOT / "data" / "tmp" / "bench_describe" / Path(a.video).stem
out.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
cap: dict = {}
with FrameSource(a.video) as src:
    tracks, meta = coarse_pass(src, reg, cfg, a.cam, capture=cap)
t_coarse = time.perf_counter() - t0
items = []
for t in tracks:
    kfs = pick_keyframes(cap["body"].get(t.track_id, []), 5)
    if not kfs:
        continue
    imgs, ups, tiers = [], [], []
    for k, c in enumerate(kfs):
        im = cv2.imdecode(np.frombuffer(c.jpg, np.uint8), cv2.IMREAD_COLOR)
        tier, (ux0, uy0, ux1, uy1) = visibility_and_upper(c.bbox, c.kpts)
        cv2.imwrite(str(out / f"t{t.track_id}_kf{k}.jpg"), im)
        imgs.append(im)
        ups.append(im[uy0:uy1, ux0:ux1] if uy1 > uy0 else im)
        tiers.append(tier)
    tier = (
        "FULL_BODY"
        if "FULL_BODY" in tiers
        else ("UPPER_BODY_ONLY" if "UPPER_BODY_ONLY" in tiers else "HEAD_SHOULDERS_ONLY")
    )
    items.append({"track": t.track_id, "imgs": imgs, "ups": ups, "tier": tier, "q": [c.q for c in kfs]})
if a.max_tracks:
    items = items[: a.max_tracks]
reg.release_all()
t1 = time.perf_counter()
sig = SigLIP("cuda")
t_sig_load = time.perf_counter() - t1
t1 = time.perf_counter()
for it in items:
    it["full"] = mean_unit(sig.encode_images(it["imgs"]))
    it["upper"] = mean_unit(sig.encode_images(it["ups"]))
t_sig = time.perf_counter() - t1
del sig
import torch  # noqa: E402

torch.cuda.empty_cache()
spec = P.spectral_mode([it["imgs"][0] for it in items[:5]])
vlm = VLM(VLMConfig(parallel=a.parallel, ctx=a.ctx))
t1 = time.perf_counter()
vlm.start()
t_start = time.perf_counter() - t1


def run(it):
    # best-quality keyframe + the keyframe furthest in time from it (another angle)
    order = np.argsort(it["q"])[::-1]
    first = int(order[0])
    second = max(range(len(it["imgs"])), key=lambda i: abs(i - first)) if len(it["imgs"]) > 1 else None
    ims = [it["imgs"][first]] + ([it["imgs"][second]] if second is not None and second != first else [])
    return vlm.chat_json(V.CLOTHING_SYSTEM, P.clothing_request(ims, spec, it["tier"]), V.CLOTHING_SCHEMA, 420)


t1 = time.perf_counter()
import subprocess  # noqa: E402
import threading  # noqa: E402

peak = [0]


def _watch():
    while not done.is_set():
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True
        )
        peak[0] = max(peak[0], int(r.stdout.strip().splitlines()[0]))
        time.sleep(1)


done = threading.Event()
threading.Thread(target=_watch, daemon=True).start()
res = vlm.map_parallel(run, items)
done.set()
t_vlm = time.perf_counter() - t1
print(f"peak GPU memory during VLM: {peak[0]} MiB")
vlm.close()
rows = []
for it, r in zip(items, res):
    attrs = P.normalise(r, spec)
    rows.append(
        {
            "track": it["track"],
            "tier": it["tier"],
            "summary": P.summary_line(attrs),
            "accessories": attrs["accessories"],
            "carried": attrs["carried_objects"],
            "vlm_summary": attrs["summary"],
            "flags": P.flags_of(attrs),
            "raw": r,
        }
    )
(out / "profiles.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
for r in rows:
    print(
        f"  T{r['track']:>3} {r['tier'][:5]} | {r['summary']} | acc={r['accessories']} carried={r['carried']}"
        f"\n        {r['vlm_summary']}"
    )
n = max(1, len(items))
print(
    f"\n{Path(a.video).name}: {len(tracks)} tracks, {len(items)} profiled | coarse {t_coarse:.1f}s | "
    f"siglip load {t_sig_load:.1f}s encode {t_sig:.2f}s | llama start {t_start:.1f}s | "
    f"VLM {t_vlm:.1f}s ({t_vlm / n:.2f}s/track, parallel={a.parallel}) | spectral={spec}"
)
