"""Motion-gated presence finder (core/presence.py) on synthetic video with a fake person detector."""

import numpy as np
import pytest

from atmcctv.appearance import episodes as E
from atmcctv.core import persons, presence
from atmcctv.core.types import PersonTrack, TrackSample

W, H = 960, 540
FPS = 2.0
RNG = np.random.default_rng(0)
BACKGROUND = RNG.integers(40, 200, (H, W, 3), dtype=np.uint8)
PERSON = RNG.integers(0, 255, (300, 120, 3), dtype=np.uint8)
POSTER_BOX = (700, 100, 820, 400)


def _frames(duration: float, person_span: tuple[float, float] | None, poster: bool, seed: int = 1):
    """(t, frame, boxes) at FPS. The person walks right while visible; the poster is part of the background."""
    rng = np.random.default_rng(seed)
    bg = BACKGROUND.copy()
    if poster:
        x0, y0, x1, y1 = POSTER_BOX
        bg[y0:y1, x0:x1] = PERSON[: y1 - y0, : x1 - x0]
    out = []
    for i in range(int(duration * FPS)):
        t = i / FPS
        f = np.clip(bg.astype(np.int16) + rng.normal(0, 1.0, bg.shape).astype(np.int16), 0, 255).astype(np.uint8)
        boxes = [POSTER_BOX] if poster else []
        if person_span and person_span[0] <= t <= person_span[1]:
            x = int(100 + 12 * (t - person_span[0]))
            f[150:450, x : x + 120] = PERSON
            boxes.append((x, 150, x + 120, 450))
        out.append((t, f, np.asarray(boxes, np.float32).reshape(-1, 4)))
    return out


def _run(frames, cfg):
    by_id = {id(f): b for _, f, b in frames}
    calls = []

    def detect(fs):
        calls.append(len(fs))
        return [by_id[id(f)] for f in fs]

    gate = presence.MotionGate(presence.motion_cfg(cfg), detect, W)
    for t, f, _ in frames:
        gate.add(t, f)
    gate.finish()
    groups = gate.groups(frames[-1][0])
    wins = persons.merge_windows([(g[0].t, g[-1].t) for g in groups], 0.0, presence.motion_cfg(cfg)["pad_s"])
    return wins, gate, sum(calls)


def test_moving_person_gives_one_padded_window(cfg):
    wins, gate, n_det = _run(_frames(60, (20.0, 30.0), poster=False), cfg)
    assert len(wins) == 1
    a, b = wins[0]
    assert a == pytest.approx(17.0, abs=0.6) and b == pytest.approx(33.0, abs=0.6)
    # gating: the detector ran on far fewer frames than were sampled (empty background + 4 s heartbeat)
    assert n_det == gate.n_detected < 0.5 * gate.n_frames


def test_static_poster_is_ignored(cfg):
    wins, _, _ = _run(_frames(60, None, poster=True), cfg)
    assert wins == []


def test_person_found_next_to_poster(cfg):
    wins, _, _ = _run(_frames(60, (20.0, 30.0), poster=True), cfg)
    assert len(wins) == 1
    assert wins[0][0] == pytest.approx(17.0, abs=0.6)


def test_single_blip_dropped_on_long_clip(cfg):
    wins, _, _ = _run(_frames(60, (20.0, 20.0), poster=False), cfg)
    assert wins == []


class _Boxes:
    def __init__(self, xy):
        self.xyxy = self
        self._xy = xy

    def __len__(self):
        return len(self._xy)

    def cpu(self):
        return self

    def numpy(self):
        return self._xy


class _Result:
    def __init__(self, xy):
        self.boxes = _Boxes(xy) if len(xy) else None


class _Model:
    def __init__(self, lookup):
        self.lookup = lookup
        self.frames = 0

    def predict(self, views, **_):
        self.frames += len(views)
        return [_Result(self.lookup(v)) for v in views]


class _Registry:
    precision = "fp32"
    device = "cpu"

    def __init__(self, model):
        self.model = model

    def person_pose(self):
        return self.model


class _Src:
    path = "synthetic.mp4"
    width, height = W, H
    start_time = 0.0

    def __init__(self, duration):
        self.duration = duration


@pytest.mark.parametrize("backend", ["motion", "scan"])
def test_presence_windows_backends(cfg, monkeypatch, backend):
    frames = _frames(60, (20.0, 30.0), poster=True)
    boxes_of = {f.tobytes()[:4096]: b for _, f, b in frames}

    def fake_iter(path, size, fps, width=None, t0=0.0, t1=None, **_):
        step = max(1, int(round(FPS / fps)))
        for t, f, _ in frames[::step]:
            if t0 <= t < (t1 if t1 is not None else 1e9):
                yield t, f

    import atmcctv.media.decode as decode

    monkeypatch.setattr(decode, "iter_frames", fake_iter)
    monkeypatch.setattr(persons, "iter_frames", fake_iter)
    cfg.coarse["presence"] = backend
    model = _Model(lambda v: boxes_of[v.tobytes()[:4096]])
    extras: dict = {}
    wins = persons.presence_windows(_Src(60.0), _Registry(model), cfg, extras=extras)
    assert len(wins) == 1
    a, b = wins[0]
    assert a <= 20.0 and b >= 30.0
    assert extras["tamper"] == []
    if backend == "motion":
        assert extras["presence_stats"][0]["detected_frames"] == model.frames < 120 / 2
        assert extras["ghosts"], "the poster box should be reported as a static ghost for stage 2"


def test_crouch_ratio():
    upright = TrackSample(0.0, np.array([0, 0, 100, 300], np.float32), np.zeros((17, 3), np.float32), 0.9, True)
    bent = TrackSample(1.0, np.array([0, 0, 200, 210], np.float32), np.zeros((17, 3), np.float32), 0.9, True)
    assert E.crouch_ratio(PersonTrack(1, "person", [upright, bent, bent, upright])) == 0.5
    assert E.crouch_ratio(PersonTrack(2, "person", [])) == 0.0
