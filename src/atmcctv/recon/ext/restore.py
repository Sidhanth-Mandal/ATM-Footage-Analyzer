"""Stage 4 of multi-view face reconstruction: restoration of the fused frontal face. Runs in the recon env.

    <recon python> restore.py --workdir <dir> --tasks <json file> --codeformer <repo> --osdface <repo> --weights <dir>

Each task: {"name": "A1_codeformer_w085", "method": "codeformer"|"osdface", "input": "stage3/A0_filled_512.png",
            "w": 0.85}
All inputs are FFHQ-aligned 512x512 RGB faces. Outputs go to <workdir>/stage4/<name>.png, results to stage4.json.
Models are loaded one at a time and freed before the next (8 GB GPU).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
import traceback
import types
from pathlib import Path

import cv2
import numpy as np

T0 = time.perf_counter()


def emit(frac: float, msg: str) -> None:
    print(json.dumps({"progress": round(float(frac), 4), "msg": msg}), flush=True)


def load_rgb(p: Path):
    import torch

    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(p)
    bgr = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_CUBIC) if bgr.shape[:2] != (512, 512) else bgr
    x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
    return x[None]


def save_rgb(p: Path, x) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    a = (x[0].clamp(0, 1).permute(1, 2, 0).cpu().float().numpy() * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(p), cv2.cvtColor(a, cv2.COLOR_RGB2BGR))


# ------------------------------------------------------------------ CodeFormer (arch only, no basicsr package)


def _codeformer(repo: Path, weights: Path):
    import torch

    # basicsr/__init__ pulls in data/train/metrics; register a tiny stand-in so only the two arch files load
    reg = types.SimpleNamespace(register=lambda *a, **k: lambda c: c)
    b = types.ModuleType("basicsr")
    bu = types.ModuleType("basicsr.utils")
    bu.get_root_logger = lambda *a, **k: logging.getLogger("basicsr")
    bur = types.ModuleType("basicsr.utils.registry")
    bur.ARCH_REGISTRY = reg
    ba = types.ModuleType("basicsr.archs")
    b.__path__, ba.__path__ = [], []
    sys.modules.update({"basicsr": b, "basicsr.utils": bu, "basicsr.utils.registry": bur, "basicsr.archs": ba})
    for name in ("vqgan_arch", "codeformer_arch"):
        spec = importlib.util.spec_from_file_location(
            f"basicsr.archs.{name}", repo / "basicsr" / "archs" / f"{name}.py"
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"basicsr.archs.{name}"] = mod
        spec.loader.exec_module(mod)
    CodeFormer = sys.modules["basicsr.archs.codeformer_arch"].CodeFormer
    net = CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9, connect_list=["32", "64", "128", "256"])
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["params_ema"])
    return net.eval().cuda()


def run_codeformer(net, x, w: float):
    import torch

    with torch.no_grad():
        y = net((x.cuda() - 0.5) / 0.5, w=float(w), adain=True)[0]
    return ((y.clamp(-1, 1) + 1) / 2).float()


# ------------------------------------------------------------------ OSDFace (one-step SD 2.1 + visual prompt embedder)


def _lenient_pickle():
    import pickle

    class _Stub:
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, state):
            pass

        def __call__(self, *a, **k):
            return self

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except (ModuleNotFoundError, AttributeError):
                return type(name, (_Stub,), {})

    return types.SimpleNamespace(Unpickler=Unpickler, load=pickle.load, __name__="lenient_pickle")


def _osdface(repo: Path, wdir: Path):
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from safetensors import safe_open

    sys.path.insert(0, str(repo))
    from lq_embed import TwoLayerConv1x1, vqvae_encoder

    sd = wdir / "sd21-base"
    od = wdir / "osdface"
    unet = UNet2DConditionModel.from_pretrained(sd, subfolder="unet", variant="fp16", torch_dtype=torch.float32)
    vae = AutoencoderKL.from_pretrained(sd, subfolder="vae", variant="fp16", torch_dtype=torch.float32)
    sched = DDIMScheduler.from_pretrained(sd, subfolder="scheduler")
    # merge the LoRA into the UNet exactly as OSDFace's infer.py --merge_lora (rank 16, alpha 16)
    alpha = 16.0 / 16.0
    sdu = unet.state_dict()
    with safe_open(str(od / "pytorch_lora_weights.safetensors"), framework="pt") as f:
        lora = {k: f.get_tensor(k) for k in f.keys()}
    merged = 0
    for k in lora:
        if "lora_A" in k:
            kb = k.replace("lora_A", "lora_B")
            uk = k.replace(".lora_A.weight", ".weight").replace("unet.", "")
            A, B = lora[k].float(), lora[kb].float()
            Wo = sdu[uk]
            if Wo.ndim == 4 and A.ndim == 4:
                d = (B.view(B.shape[0], -1) @ A.view(A.shape[0], -1)).view(Wo.shape)
            else:
                d = B.view(B.shape[0], -1) @ A.view(A.shape[0], -1)
                d = d.view(Wo.shape)
            sdu[uk] = Wo + alpha * d
            merged += 1
        elif "lora.up.weight" in k:
            kd = k.replace("lora.up.weight", "lora.down.weight")
            uk = k.replace(".lora.up.weight", ".weight").replace("unet.", "")
            sdu[uk] = sdu[uk] + alpha * (lora[k].float() @ lora[kd].float())
            merged += 1
    unet.load_state_dict(sdu)
    args = types.SimpleNamespace(
        cat_prompt_embedding=False,
        use_pos_embedding=False,
        use_att_pool=False,
        learnable_pos_emb=False,
        img_encoder_weight=str(od / "associate_2.ckpt"),
    )
    # associate_2.ckpt is a Lightning checkpoint; only its state_dict is used, so unknown classes
    # (pytorch_lightning callbacks, hparams) are replaced by inert stand-ins instead of installing Lightning.
    real_load = torch.load
    torch.load = lambda f, *a, **k: real_load(f, *a, **{**k, "pickle_module": _lenient_pickle()})
    try:
        enc = vqvae_encoder(args)
    finally:
        torch.load = real_load
    emb = TwoLayerConv1x1(512, 1024)
    emb.load_state_dict(torch.load(od / "embedding_change_weights.pth", map_location="cpu", weights_only=False))
    dt = torch.float16
    m = types.SimpleNamespace(
        unet=unet.to("cuda", dt).eval(),
        vae=vae.to("cuda", dt).eval(),
        enc=enc.to("cuda", dt).eval(),
        emb=emb.to("cuda", dt).eval(),
        acp=sched.alphas_cumprod.to("cuda"),
        t=399,
        dtype=dt,
        merged=merged,
    )
    return m


def run_osdface(m, x):
    import torch

    with torch.no_grad():
        lq = (x.cuda() * 2 - 1).to(m.dtype)
        pe = m.enc(lq).reshape(lq.shape[0], 77, -1)
        pe = m.emb(pe)
        lat = m.vae.encode(lq).latent_dist.sample() * m.vae.config.scaling_factor
        pred = m.unet(lat, m.t, encoder_hidden_states=pe).sample
        a = m.acp[m.t].double()
        x0 = ((lat.double() - (1 - a).sqrt() * pred.double()) / a.sqrt()).to(m.dtype)
        y = m.vae.decode(x0 / m.vae.config.scaling_factor).sample.clamp(-1, 1)
    return (y * 0.5 + 0.5).float()


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--codeformer", required=True)
    ap.add_argument("--osdface", required=True)
    ap.add_argument("--weights", required=True)
    args = ap.parse_args()
    wd, wdir = Path(args.workdir), Path(args.weights)
    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    torch.manual_seed(114)
    results = {}
    order = sorted(tasks, key=lambda t: t["method"])  # group by model -> each model loaded once
    loaded, model = None, None
    for i, t in enumerate(order):
        name, method = t["name"], t["method"]
        t1 = time.perf_counter()
        try:
            if loaded != method:
                model = None
                torch.cuda.empty_cache()
                emit(i / len(order), f"loading {method}")
                if method == "codeformer":
                    model = _codeformer(Path(args.codeformer), wdir / "codeformer" / "codeformer.pth")
                elif method == "osdface":
                    if not (wdir / "sd21-base/unet/diffusion_pytorch_model.fp16.safetensors").exists():
                        raise FileNotFoundError("SD 2.1 base UNet not downloaded yet")
                    model = _osdface(Path(args.osdface), wdir)
                else:
                    raise ValueError(f"unknown method {method}")
                loaded = method
            torch.cuda.reset_peak_memory_stats()
            x = load_rgb(wd / t["input"])
            y = run_codeformer(model, x, t.get("w", 0.85)) if method == "codeformer" else run_osdface(model, x)
            save_rgb(wd / "stage4" / f"{name}.png", y)
            results[name] = {
                "ok": True,
                "method": method,
                "params": {k: v for k, v in t.items() if k not in ("name", "method", "input")},
                "input": t["input"],
                "path": f"stage4/{name}.png",
                "elapsed_s": round(time.perf_counter() - t1, 2),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
            }
        except Exception as e:  # one failed restorer must not lose the others
            results[name] = {
                "ok": False,
                "method": method,
                "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-1500:],
            }
            loaded, model = None, None
            torch.cuda.empty_cache()
        emit((i + 1) / len(order), f"{name} done")
    (wd / "stage4.json").write_text(
        json.dumps({"tasks": results, "elapsed_s": round(time.perf_counter() - T0, 2)}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-4000:]}), flush=True)
        sys.exit(2)
