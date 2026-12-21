"""Does the JSON-schema grammar limit decode speed? Time one crop with/without response_format, 1 and 4 slots."""

import glob
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import cv2  # noqa: E402

from atmcctv.appearance import profile as P  # noqa: E402
from atmcctv.appearance import vocab as V  # noqa: E402
from atmcctv.vlm.client import VLM, VLMConfig  # noqa: E402

crops = sorted(glob.glob(str(ROOT / "data/tmp/bench_describe/*/t*_kf0.jpg")))[:8]
ims = [cv2.imread(c) for c in crops]
slots = int(sys.argv[1]) if len(sys.argv) > 1 else 4
vlm = VLM(VLMConfig(parallel=slots, ctx=4096 * slots))
vlm.start()


def with_schema(im):
    return vlm.chat_json(
        V.CLOTHING_SYSTEM, P.clothing_request([im], "RGB_VISIBLE", "FULL_BODY"), V.CLOTHING_SCHEMA, 420
    )


def no_schema(im):
    c = P.clothing_request([im], "RGB_VISIBLE", "FULL_BODY")
    c[-1]["text"] += (
        " Reply with one JSON object with these keys: " + ", ".join(V.CLOTHING_SCHEMA["schema"]["required"]) + "."
    )
    raw = vlm._post(
        {
            "messages": [{"role": "system", "content": V.CLOTHING_SYSTEM}, {"role": "user", "content": c}],
            "response_format": {"type": "json_object"},
            "temperature": 0.05,
            "max_tokens": 420,
        }
    )
    return raw


for name, fn in (("schema", with_schema), ("json_object", no_schema)):
    t = time.perf_counter()
    r = vlm.map_parallel(fn, ims)
    print(f"{name:12s} {slots} slots: {time.perf_counter() - t:.1f}s for {len(ims)}")
print(r[0])
vlm.close()
