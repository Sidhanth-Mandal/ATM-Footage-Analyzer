"""Stage 3 of multi-view face reconstruction. Runs in the isolated recon environment (not the app venv).

    <recon python> geom.py --workdir <dir> --rdf <RealDenseFace repo>

Reads   <workdir>/stage1.json  (keyframes: full frame PNG, validity mask PNG, SCRFD box, quality)
Writes  <workdir>/stage3/...   (UV atlas + coverage, frontal renders, FFHQ-aligned 512 crops) and stage3.json

Method
  1. RealDenseFace predicts dense FLAME-vertex correspondences, relative depth and uncertainty per keyframe.
     Vertices that land on occluders (cap, sunglasses, hand, mask; from the stage-1 mask) get "invisible" variance.
  2. One shared FLAME identity is fitted to all keyframes jointly (per-frame pose/expression, one camera),
     using RealDenseFace's CUDA Gauss-Newton solver. Keyframes with large reprojection error are dropped.
  3. Every keyframe is projected onto the FLAME UV atlas. Per-texel weight =
        z-buffer visibility x occlusion mask x cos(normal, view)^3 x keyframe quality x resolution x confidence.
     Keyframes are exposure-matched to the reference keyframe (LAB gain/bias over shared skin), then fused with
     two-band blending (smooth low band, sharp high band) so seams and ghosting stay small.
  4. The fused atlas is rendered on the neutral, frontal identity mesh (flat ambient light, no relighting),
     and warped to the FFHQ 512 framing used by face restorers. Unobserved areas stay grey/hatched in the
     observed-only image; a second "filled" image mirrors the other side of the face into holes (for restorers).
Progress is printed as JSON lines: {"progress": 0.4, "msg": "..."}.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

T0 = time.perf_counter()

# FFHQ 512 five-point template (left eye, right eye, nose, left mouth, right mouth) in image coordinates
FFHQ_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19366],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    np.float32,
)
EYEBALL_START = 3931  # FLAME 2023: vertices >= 3931 belong to the two eyeballs
BG = 0.90  # passport-style light grey background
HOLE = 0.55  # unobserved texels in the observed-only render


def emit(frac: float, msg: str) -> None:
    print(json.dumps({"progress": round(float(frac), 4), "msg": msg}), flush=True)


def log(msg: str) -> None:
    print(json.dumps({"log": msg}), flush=True)


# ---------------------------------------------------------------------------------------------- helpers


def vertex_normals(v, faces):
    import torch

    f = faces.long()
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
    n = torch.zeros_like(v)
    for i in range(3):
        n.index_add_(0, f[:, i], fn)
    return torch.nn.functional.normalize(n, dim=-1)


def gauss_blur(x, sigma: float):
    """Separable Gaussian blur of (N,C,H,W)."""
    import torch
    import torch.nn.functional as F

    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), kx, groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), ky, groups=c)


def norm_blur(img, valid, sigma: float):
    """Normalised convolution: blur only over valid texels. img (1,C,H,W), valid (1,1,H,W) float."""
    num = gauss_blur(img * valid, sigma)
    den = gauss_blur(valid, sigma)
    return num / den.clamp_min(1e-6), den


def to_u8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def save_rgb(path: Path, rgb01: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(to_u8(rgb01), cv2.COLOR_RGB2BGR))


def heat(cov01: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Coverage heatmap (RGB 0..1): dark blue = unobserved, red = seen well in several views."""
    h = cv2.applyColorMap(to_u8(cov01), cv2.COLORMAP_TURBO)
    h = cv2.cvtColor(h, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if valid is not None:
        h = np.where(valid[..., None], h, BG)
    return h


def hatch(h: int, w: int, period: int = 14) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return ((xx + yy) % period) < 2


# ---------------------------------------------------------------------------------------------- photometry


def match_lab(src: np.ndarray, ref: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, dict]:
    """Per-channel LAB gain/bias mapping src -> ref over mask m. Returns corrected src (RGB 0..1)."""
    if m.sum() < 400:
        return src, {"applied": False, "overlap_texels": int(m.sum())}
    sl = cv2.cvtColor(src.astype(np.float32), cv2.COLOR_RGB2LAB)
    rl = cv2.cvtColor(ref.astype(np.float32), cv2.COLOR_RGB2LAB)
    out = sl.copy()
    params = []
    for c in range(3):
        x, y = sl[..., c][m].astype(np.float64), rl[..., c][m].astype(np.float64)
        if c == 0:
            # robust moment matching (a least-squares slope is biased towards 0 by pixel noise / misalignment)
            sx = np.subtract(*np.percentile(x, [90, 10]))
            sy = np.subtract(*np.percentile(y, [90, 10]))
            a = float(np.clip(sy / max(sx, 1e-3), 0.6, 1.6))
            b = float(np.median(y) - a * np.median(x))
        else:  # chroma: bias only (gain on chroma amplifies compression noise)
            a, b = 1.0, float(np.median(y - x))
        out[..., c] = a * sl[..., c] + b
        params.append([round(a, 4), round(b, 3)])
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    rgb = np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0, 1)
    return rgb, {"applied": True, "overlap_texels": int(m.sum()), "lab_gain_bias": params}


# ---------------------------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--rdf", required=True, help="RealDenseFace repository root")
    ap.add_argument("--uv_size", type=int, default=1024)
    ap.add_argument("--render_size", type=int, default=1024)
    ap.add_argument(
        "--max_reproj_iod",
        type=float,
        default=0.30,
        help="drop keyframes whose median reprojection error exceeds this fraction of the IOD",
    )
    ap.add_argument("--fov_min", type=float, default=15.0)
    ap.add_argument("--fov_max", type=float, default=85.0)
    ap.add_argument("--render_expression", choices=("observed", "neutral"), default="observed")
    args = ap.parse_args()

    wd = Path(args.workdir)
    rdf = Path(args.rdf)
    out = wd / "stage3"
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((wd / "stage1.json").read_text(encoding="utf-8"))
    kfs = man["keyframes"]
    W, H = int(man["frame_size"][0]), int(man["frame_size"][1])

    sys.path.insert(0, str(rdf))
    import common.fix_chumpy  # noqa: F401  (numpy/inspect shims needed to unpickle FLAME)
    import torch
    import torch.nn.functional as F
    import nvdiffrast.torch as dr
    from common.config import INVISIBLE_LOG_VAR
    from common.types import FittingOutput, InferenceOutput
    from tracker import (
        FLAMEConfig,
        GNFlameOptimizer,
        GNFlameOptimizerConfig,
        RealDenseFaceInferenceConfig,
        RealDenseFaceInferencer,
        load_fitting_config,
    )
    from camera import PerspectiveCamera

    torch.set_grad_enabled(False)
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    class Inferencer(RealDenseFaceInferencer):
        # boxes come from the app's SCRFD tracker, so RealDenseFace's own detector (torch.compile) is not needed
        def _create_face_detector(self):
            return None

    flame_cfg = FLAMEConfig(
        flame_model_path=str(rdf / "weights/flame/flame2023.pkl"),
        flame_assets_path=str(rdf / "weights/flame/flame_assets.npz"),
        num_expressions=100,
    )
    emit(0.02, "loading RealDenseFace ViT-B")
    inf = Inferencer(
        RealDenseFaceInferenceConfig(
            model_config_path=str(rdf / "configs/model/vitb.yaml"),
            model_weights_path=str(rdf / "weights/realdenseface/vitb.pth"),
            flame=flame_cfg,
            device="cuda",
            compile_model=False,
            filter_occluded_vertices=True,
        )
    )

    # ------------------------------------------------------------------ 1. dense correspondences per keyframe
    frames, masks, infs, info = [], [], [], []
    for i, kf in enumerate(kfs):
        bgr = cv2.imread(str(wd / kf["frame_path"]), cv2.IMREAD_COLOR)
        mk = cv2.imread(str(wd / kf["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if bgr is None or mk is None:
            raise RuntimeError(f"keyframe {i} image or mask missing")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        o = inf.run(rgb, np.asarray(kf["bbox"], np.float32))
        o = inf.run(rgb, o.face_bbox)  # second pass on RealDenseFace's own refined box
        vc = o.vertex_coord.copy()
        lv_c, lv_d = o.vertex_coord_log_var.copy(), o.vertex_depth_log_var.copy()
        xi = np.clip(np.round(vc[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(vc[:, 1]).astype(int), 0, H - 1)
        inb = (vc[:, 0] >= 0) & (vc[:, 0] < W) & (vc[:, 1] >= 0) & (vc[:, 1] < H)
        occluded = (mk[yi, xi] < 128) | ~inb
        lv_c[occluded] = INVISIBLE_LOG_VAR
        lv_d[occluded] = INVISIBLE_LOG_VAR
        infs.append(
            InferenceOutput(
                vertex_coord=vc,
                vertex_coord_log_var=lv_c,
                vertex_depth=o.vertex_depth,
                vertex_depth_log_var=lv_d,
                face_bbox=o.face_bbox,
                image_width=W,
                image_height=H,
            )
        )
        frames.append(rgb)
        masks.append(mk)
        info.append({"kf": i, "masked_vertex_frac": round(float(occluded.mean()), 4)})
        emit(0.05 + 0.25 * (i + 1) / len(kfs), f"dense correspondences {i + 1}/{len(kfs)}")
    del inf
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------ 2. shared-identity multi-view fit
    opt_cfg = load_fitting_config(
        str(rdf / "configs/fitting/video_offline.yaml"), GNFlameOptimizerConfig, flame=flame_cfg, device="cuda"
    )
    opt_cfg.fov_y_min, opt_cfg.fov_y_max = float(args.fov_min), float(args.fov_max)
    opt = GNFlameOptimizer(opt_cfg)
    ref = int(man["reference"])
    emit(0.32, "fitting reference keyframe (camera field-of-view search)")
    fit_ref = opt.fit_frame(infs[ref], camera=None)
    fov = float(fit_ref.camera_fov_y)
    cam = opt._build_config_camera(W, H, fov)
    view, viewproj = opt._single_camera_matrices(cam)
    id_ref = fit_ref.identity.detach().cpu().numpy()
    xs = []
    for i in range(len(kfs)):
        xs.append(opt.fit_frame(infs[i], camera=cam, init_identity=id_ref).x if i != ref else fit_ref.x)
        emit(0.32 + 0.13 * (i + 1) / len(kfs), f"per-view pose {i + 1}/{len(kfs)}")

    def stack(attr):
        return torch.from_numpy(np.stack([getattr(o, attr) for o in infs])).to(dev, torch.float32)

    vc_all = stack("vertex_coord")
    vc_all[..., 0] /= float(W)
    vc_all[..., 1] /= float(H)
    vd_all, lvc_all, lvd_all = stack("vertex_depth"), stack("vertex_coord_log_var"), stack("vertex_depth_log_var")
    lvc_all = opt._apply_eye_region_boost(lvc_all)
    x0 = torch.stack([x.reshape(-1) for x in xs]).to(dev)

    def joint(sel: list[int]):
        idx = torch.as_tensor(sel, device=dev)
        return opt._register(
            view,
            viewproj,
            vc_all[idx],
            vd_all[idx],
            lvc_all[idx],
            lvd_all[idx],
            init_identity=None,
            init_x=x0[idx],
            num_iters=30,
        )

    emit(0.47, f"joint shared-identity fit over {len(kfs)} views")
    use = list(range(len(kfs)))
    identity, X = joint(use)

    def reproj(identity, X, sel):
        V, _ = opt.decode(FittingOutput(identity=identity, x=X))
        V = V.reshape(len(sel), -1, 3)
        Vh = F.pad(V, [0, 1], value=1.0)
        clip = Vh @ viewproj[0].T
        ndc = clip[..., :2] / clip[..., 3:4].clamp_min(1e-6)
        px = torch.stack([(ndc[..., 0] * 0.5 + 0.5) * W, (ndc[..., 1] * 0.5 + 0.5) * H], -1)
        errs = []
        for j, k in enumerate(sel):
            pred = torch.from_numpy(infs[k].vertex_coord).to(dev)
            ok = torch.from_numpy(infs[k].vertex_coord_log_var[:, 0] < 5.0).to(dev)
            e = (px[j] - pred).norm(dim=-1)[ok]
            errs.append(float(e.median().item()) if e.numel() > 50 else float("inf"))
        return V, errs

    V, errs = reproj(identity, X, use)
    bad = [k for k, e in zip(use, errs) if e > args.max_reproj_iod * max(8.0, float(kfs[k]["iod"])) and k != ref]
    if bad and len(use) - len(bad) >= 2:
        log(f"dropping keyframes with poor fit: {bad}")
        use = [k for k in use if k not in bad]
        identity, X = joint(use)
        V, errs = reproj(identity, X, use)
    for k, e in zip(use, errs):
        info[k]["reproj_px"] = round(e, 3)
    for k in bad:
        info[k]["dropped"] = "reprojection error too large"
    emit(0.6, "fit done")

    # ------------------------------------------------------------------ 3. UV baking
    assets = np.load(rdf / "weights/flame/flame_assets.npz")
    faces = torch.from_numpy(assets["faces"].astype(np.int32)).to(dev).contiguous()
    uv_faces = torch.from_numpy(assets["uv_faces"].astype(np.int32)).to(dev).contiguous()
    uvs = torch.from_numpy(assets["uvs"].astype(np.float32)).to(dev)
    vuv = torch.from_numpy(assets["vertex_uvs"].astype(np.float32)).to(dev)
    key_faces = np.asarray(assets["key_region_faces"])
    S = int(args.uv_size)
    glctx = dr.RasterizeCudaContext()
    uv_clip = torch.cat([uvs * 2 - 1, torch.zeros_like(uvs[:, :1]), torch.ones_like(uvs[:, :1])], 1)[None].contiguous()
    rast_uv, _ = dr.rasterize(glctx, uv_clip, uv_faces, (S, S))
    texel_ok = rast_uv[0, ..., 3] > 0
    tri = (rast_uv[0, ..., 3].long() - 1).clamp_min(0)

    # texels that belong to the facial key region (forehead-to-chin, ear to ear)
    key_set = {tuple(sorted(f)) for f in key_faces.tolist()}
    is_key_face = torch.tensor([tuple(sorted(f)) in key_set for f in assets["faces"].tolist()], device=dev)
    key_tex = texel_ok & is_key_face[tri]
    eyeball_face = torch.from_numpy((assets["faces"] >= EYEBALL_START).all(1)).to(dev)

    cam_pos = cam.get_pos.to(dev, torch.float32)
    q_all = np.array([float(kfs[k]["utility"]) for k in range(len(kfs))])
    iod_all = np.array([float(kfs[k]["iod"]) for k in range(len(kfs))])
    res_w = np.clip(iod_all / max(1.0, iod_all[use].max()), 0.15, 1.0)
    cols, wts = {}, {}
    for j, k in enumerate(use):
        Vk = V[j]
        clip = F.pad(Vk, [0, 1], value=1.0) @ viewproj[0].T
        rast_img, _ = dr.rasterize(glctx, clip[None].contiguous(), faces, (H, W))
        depth_img, _ = dr.interpolate(clip[None, :, 3:4].contiguous(), rast_img, faces)
        depth_img = torch.where(rast_img[..., 3:4] > 0, depth_img, torch.full_like(depth_img, 1e6))
        P, _ = dr.interpolate(Vk[None].contiguous(), rast_uv, faces)  # (1,S,S,3)
        N, _ = dr.interpolate(vertex_normals(Vk, faces)[None].contiguous(), rast_uv, faces)
        N = F.normalize(N[0], dim=-1)
        conf_v = (torch.from_numpy(infs[k].vertex_coord_log_var[:, 0] < 10.0).float().to(dev))[:, None]
        CONF, _ = dr.interpolate(conf_v[None].contiguous(), rast_uv, faces)
        pc = F.pad(P[0], [0, 1], value=1.0) @ viewproj[0].T
        w_ = pc[..., 3:4].clamp_min(1e-6)
        ndc = pc[..., :2] / w_
        grid = ndc.view(1, S, S, 2)  # x in [-1,1] over width, y over height (rows top->bottom)
        img_t = torch.from_numpy(frames[k]).to(dev).permute(2, 0, 1)[None].float() / 255.0
        msk_t = torch.from_numpy(masks[k]).to(dev)[None, None].float() / 255.0
        col = F.grid_sample(img_t, grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
        msk = F.grid_sample(msk_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
        dimg = F.grid_sample(
            depth_img.permute(0, 3, 1, 2), grid, mode="nearest", padding_mode="border", align_corners=False
        )[0, 0]
        visible = w_[..., 0] <= dimg + 0.008
        inb = (ndc.abs() <= 1.0).all(-1)
        vdir = F.normalize(cam_pos.view(1, 1, 3) - P[0], dim=-1)
        cosang = (N * vdir).sum(-1).clamp_min(0.0)
        w = (texel_ok & visible & inb).float() * msk * cosang**3 * CONF[0, ..., 0]
        w = w * float(q_all[k]) * float(res_w[k])
        w = torch.where(w > 1e-4, w, torch.zeros_like(w))
        cols[k] = col.permute(1, 2, 0).cpu().numpy()
        wts[k] = w.cpu().numpy()
        info[k]["texel_share_raw"] = float((w > 0).float().mean().item())
        emit(0.62 + 0.15 * (j + 1) / len(use), f"projecting view {j + 1}/{len(use)} onto the UV atlas")

    # exposure / white-balance alignment over mutually visible key-region skin. The photometric reference is the
    # view that contributes most facial texels (not necessarily the geometric reference, which may look down).
    keyn = key_tex.cpu().numpy()
    pref = max(use, key=lambda k: float(wts[k][keyn].sum()))
    for k in use:
        if k == pref:
            info[k]["photometric"] = {"reference": True}
            continue
        m = keyn & (wts[k] > 0.05 * wts[k].max()) & (wts[pref] > 0.05 * wts[pref].max())
        cols[k], info[k]["photometric"] = match_lab(cols[k], cols[pref], m)

    # two-band fusion
    emit(0.8, "two-band multi-view blending")
    sig = S / 160.0
    num_l = torch.zeros(1, 3, S, S, device=dev)
    den_l = torch.zeros(1, 1, S, S, device=dev)
    num_h = torch.zeros(1, 3, S, S, device=dev)
    den_h = torch.zeros(1, 1, S, S, device=dev)
    for k in use:
        c = torch.from_numpy(cols[k]).to(dev).permute(2, 0, 1)[None]
        w = torch.from_numpy(wts[k]).to(dev)[None, None]
        v = (w > 0).float()
        low, _ = norm_blur(c, v, sig)
        high = (c - low) * v
        wl = gauss_blur(w, sig) * v  # smooth weights -> seamless illumination
        wh = w**4  # sharp weights -> detail from the single best view per texel
        num_l += wl * low
        den_l += wl
        num_h += wh * high
        den_h += wh
    fused = num_l / den_l.clamp_min(1e-8) + num_h / den_h.clamp_min(1e-12)
    cov_raw = sum(torch.from_numpy(wts[k]).to(dev) for k in use)
    observed = (cov_raw > 0.01 * max(1e-6, float(q_all[use].mean()))) & texel_ok
    fused = fused[0].permute(1, 2, 0).clamp(0, 1)
    cov01 = (1 - torch.exp(-cov_raw / max(1e-6, 0.6 * float(q_all[use].mean())))).clamp(0, 1)
    face_cov_ratio = float(observed[key_tex].float().mean().item())
    contrib = {}
    for k in use:
        wk = torch.from_numpy(wts[k]).to(dev)
        contrib[k] = float((wk[key_tex].sum() / cov_raw[key_tex].sum().clamp_min(1e-9)).item())
        info[k]["key_region_share"] = round(contrib[k], 4)

    # mirror fill (face symmetry) for holes, then inpaint the rest; used only for the restorer inputs
    emit(0.84, "mirror fill of unobserved regions")
    v_can, _ = opt._calc_canonical_flame(identity)
    vc_np = v_can.detach().cpu().numpy()
    from scipy.spatial import cKDTree

    mirrored = vc_np * np.array([-1, 1, 1], np.float32)
    mir_idx = torch.from_numpy(cKDTree(vc_np).query(mirrored)[1].astype(np.int64)).to(dev)
    fv = faces.long()[tri]  # (S,S,3) vertex ids per texel
    b0, b1 = rast_uv[0, ..., 0], rast_uv[0, ..., 1]
    bary = torch.stack([b0, b1, 1 - b0 - b1], -1)
    muv = (vuv[mir_idx[fv]] * bary[..., None]).sum(-2)  # mirrored texel's UV
    mgrid = (muv * 2 - 1).view(1, S, S, 2)
    fz = fused.permute(2, 0, 1)[None]
    m_col = F.grid_sample(fz, mgrid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    m_obs = F.grid_sample(observed.float()[None, None], mgrid, mode="bilinear", align_corners=False)[0, 0] > 0.5
    use_m = texel_ok & ~observed & m_obs
    # feather: weakly seen texels (grazing angles, edges) fade towards the mirrored side instead of a hard seam
    m_cov = F.grid_sample((cov01 * observed)[None, None], mgrid, mode="bilinear", align_corners=False)[0, 0]
    a_obs = gauss_blur((cov01 * observed).clamp(0, 0.5)[None, None] / 0.5, S / 256.0)[0, 0].clamp(0, 1)
    a_obs = torch.where(m_cov > cov01 * observed, a_obs, torch.ones_like(a_obs))
    blend = a_obs[..., None] * fused + (1 - a_obs[..., None]) * m_col
    filled = torch.where(use_m[..., None], m_col, torch.where((observed & m_obs)[..., None], blend, fused))
    known = observed | use_m
    filled_np = filled.cpu().numpy()
    known_np = known.cpu().numpy()
    tex_np = texel_ok.cpu().numpy()
    hole = tex_np & ~known_np
    if hole.any():
        small = cv2.resize(to_u8(filled_np), (S // 2, S // 2), interpolation=cv2.INTER_AREA)
        hs = cv2.resize(hole.astype(np.uint8) * 255, (S // 2, S // 2), interpolation=cv2.INTER_NEAREST)
        inp = cv2.inpaint(small, hs, 9, cv2.INPAINT_TELEA)
        inp = cv2.resize(inp, (S, S), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        filled_np = np.where(hole[..., None], inp, filled_np)
    filled_t = torch.from_numpy(filled_np).to(dev)
    mirror_ratio = float(use_m[key_tex].float().mean().item())

    # ------------------------------------------------------------------ 4. frontal neutral render
    emit(0.88, "rendering the frontal face")
    # Frontal head (global + neck rotation = 0, no translation) but the subject's own average expression,
    # jaw, eyelid and eyeball pose over the keyframes: the texture was recorded with that face shape, so the
    # eye and mouth regions line up (a wide-open neutral FLAME face makes lowered eyelids look hollow).
    xr = X.reshape(len(use), -1)
    wq = torch.tensor([float(contrib.get(k, 0.0)) for k in use], device=dev).clamp_min(1e-6)
    x_r = (xr * (wq / wq.sum())[:, None]).sum(0)
    ps = opt.pose_start
    if args.render_expression == "neutral":
        x_r = torch.zeros_like(x_r)
    x_r[ps : ps + 6] = 0.0  # global + neck rotation
    x_r[opt.trans_start : opt.dim_x] = 0.0  # translation
    Vn, _ = opt.decode(FittingOutput(identity=identity, x=x_r))
    Vn = Vn.reshape(-1, 3)
    key_v = torch.from_numpy(np.unique(key_faces)).to(dev).long()
    kv = Vn[key_v]
    lo, hi = kv.min(0).values, kv.max(0).values
    center = (lo + hi) / 2
    face_h = float((hi - lo)[1])
    R = int(args.render_size)
    fov_r = math.radians(14.0)
    dist = face_h * 1.6 / (2 * math.tan(fov_r / 2))
    rcam = PerspectiveCamera(
        fov_y=fov_r,
        rot=np.diag([1.0, -1.0, -1.0]).astype(np.float32),
        pos=np.array([float(center[0]), float(center[1]), float(center[2]) + dist], np.float32),
        width=R,
        height=R,
    )
    rvp = rcam.get_full_proj.to(dev, torch.float32)
    rclip = (F.pad(Vn, [0, 1], value=1.0) @ rvp.T)[None].contiguous()
    rast_r, _ = dr.rasterize(glctx, rclip, faces, (R, R))
    tc, _ = dr.interpolate(uvs[None].contiguous(), rast_r, uv_faces)
    fg = rast_r[0, ..., 3] > 0

    def tex(t):
        return dr.texture(t[None].contiguous(), tc, filter_mode="linear", boundary_mode="clamp")[0]

    r_obs = tex(fused.contiguous())
    r_fill = tex(filled_t.contiguous())
    r_cov = tex(torch.where(observed, cov01, torch.zeros_like(cov01))[..., None].contiguous())[..., 0]
    r_seen = tex(observed.float()[..., None].contiguous())[..., 0] > 0.5
    bgc = torch.full_like(r_obs, BG)
    hatch_t = torch.from_numpy(hatch(R, R)).to(dev)
    hole_col = torch.where(hatch_t[..., None], torch.full_like(r_obs, 0.35), torch.full_like(r_obs, HOLE))
    a0 = torch.where((fg & r_seen)[..., None], r_obs, torch.where(fg[..., None], hole_col, bgc))
    # soften the silhouette against the background
    alpha = gauss_blur(fg.float()[None, None], 1.2)[0, 0].clamp(0, 1)[..., None]
    a0f = r_fill * alpha + bgc * (1 - alpha)
    a0 = a0 * alpha + bgc * (1 - alpha)
    covr = torch.from_numpy(heat(r_cov.cpu().numpy(), fg.cpu().numpy())).to(dev)

    # 5-point landmarks of the render from the mesh: iris centres + nose tip (eyeball verts excluded)
    def proj_r(p):
        c = F.pad(p, [0, 1], value=1.0) @ rvp.T
        n = c[..., :2] / c[..., 3:4]
        return torch.stack([(n[..., 0] * 0.5 + 0.5) * R, (n[..., 1] * 0.5 + 0.5) * R], -1)

    iris_a = Vn[3931:4477].mean(0)
    iris_b = Vn[4477:5023].mean(0)
    head = Vn[:EYEBALL_START]
    mid = (head[:, 0] - center[0]).abs() < 0.01
    nose = head[mid][head[mid][:, 2].argmax()]
    pts = proj_r(torch.stack([iris_a, iris_b, nose])).cpu().numpy()
    eyes = pts[:2][np.argsort(pts[:2, 0])]
    src3 = np.stack([eyes[0], eyes[1], pts[2]]).astype(np.float32)
    M, _ = cv2.estimateAffinePartial2D(src3, FFHQ_512[:3], method=cv2.LMEDS)
    if M is None:
        raise RuntimeError("could not compute the FFHQ alignment of the render")

    def align(img01: np.ndarray, border=BG) -> np.ndarray:
        return cv2.warpAffine(
            img01.astype(np.float32),
            M,
            (512, 512),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(border, border, border),
        )

    a0_np, a0f_np, covr_np = a0.cpu().numpy(), a0f.cpu().numpy(), covr.cpu().numpy()
    save_rgb(out / "A0_render.png", a0_np)
    save_rgb(out / "A0_filled_render.png", a0f_np)
    save_rgb(out / "coverage_render.png", covr_np)
    save_rgb(out / "A0_512.png", align(a0_np))
    save_rgb(out / "A0_filled_512.png", align(a0f_np))
    save_rgb(out / "coverage_512.png", align(covr_np))
    seen_512 = cv2.warpAffine((fg & r_seen).float().cpu().numpy(), M, (512, 512), flags=cv2.INTER_LINEAR)
    cv2.imwrite(str(out / "observed_mask_512.png"), to_u8(seen_512))
    save_rgb(out / "uv_atlas.png", np.where(observed.cpu().numpy()[..., None], fused.cpu().numpy(), HOLE))
    save_rgb(out / "uv_coverage.png", heat(cov01.cpu().numpy() * observed.cpu().numpy(), tex_np))
    np.savez_compressed(
        out / "flame_fit.npz",
        identity=identity.cpu().numpy(),
        x=X.cpu().numpy(),
        used_keyframes=np.asarray(use),
        fov_y_deg=np.float32(fov),
    )
    lmk_512 = (np.c_[src3, np.ones(3)] @ M.T).astype(np.float32)

    res = {
        "geometry_engine": "RealDenseFace ViT-B + FLAME 2023 (shared-identity Gauss-Newton, multi-view)",
        "camera_fov_y_deg": round(fov, 3),
        "used_keyframes": use,
        "dropped_keyframes": bad,
        "reference_keyframe": ref,
        "per_keyframe": info,
        "facial_uv_coverage_ratio": round(face_cov_ratio, 4),
        "mirror_filled_ratio": round(mirror_ratio, 4),
        "inpainted_ratio": round(float(hole[keyn].mean()) if keyn.any() else 0.0, 4),
        "landmarks_512_eyes_nose": lmk_512.round(2).tolist(),
        "outputs": {
            k: f"stage3/{k}.png"
            for k in (
                "A0_512",
                "A0_filled_512",
                "coverage_512",
                "observed_mask_512",
                "A0_render",
                "A0_filled_render",
                "coverage_render",
                "uv_atlas",
                "uv_coverage",
            )
        },
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "elapsed_s": round(time.perf_counter() - T0, 2),
    }
    (wd / "stage3.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    emit(1.0, "geometry stage done")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # report a clean error line for the worker
        print(json.dumps({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-4000:]}), flush=True)
        sys.exit(2)
