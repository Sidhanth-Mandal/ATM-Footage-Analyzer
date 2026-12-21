"""Self-contained HTML dashboard for the CLI (`atmcctv index/search/list-suspicious --report`).

Adapted from the teammate v5 `generate_html_report`: suspicious-episode alert cards with scene strips, then
person cards with clothing / accessory / carried-object badges and keyframe thumbnails. Images are linked
as local file URIs (the report is for the machine that holds the case data). Every value is HTML-escaped.
"""

from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path

ALERT_MIN_SCORE = 38  # same cut-off as the "medium" risk level and the API alerts default


def _e(v) -> str:
    return escape(str(v)) if v is not None else ""


def fmt_ts(sec: float) -> str:
    m, s = divmod(max(0, int(round(sec))), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _h(v) -> str:
    return _e(str(v).replace("_", " ")) if v else ""


def _thumbs(images: list[tuple[float, Path]], limit: int) -> str:
    out = []
    for pts, p in images[:limit]:
        if p and Path(p).exists():
            out.append(
                f'<div class="thumb"><img src="{_e(Path(p).resolve().as_uri())}" alt="frame"/>'
                f'<div class="cap">{pts:.1f}s</div></div>'
            )
    return "".join(out)


def alert_card(a: dict) -> str:
    """a: clip_name, idx, t_start, t_end, risk_level, risk_score, categories, transaction_behavior, reasoning,
    telemetry, snapshots [(pts, path)]."""
    lvl = str(a.get("risk_level") or "medium").lower()
    tel = a.get("telemetry") or {}
    cats = "".join(f'<span class="badge warn">{_h(c)}</span>' for c in a.get("categories") or [] if c != "none")
    kins = "".join(f'<span class="badge kin">{_h(k)}</span>' for k in tel.get("kinematic_flags") or [])
    return f"""
    <div class="card susp {_e(lvl)}">
      <div class="card-head">
        <div>
          <span class="risk-pill {_e(lvl)}">{_e(lvl.upper())} · {_e(a.get("risk_score", 0))}/100</span>
          <span class="vid">{_e(a.get("clip_name"))}</span>
          <span class="ts">{fmt_ts(a["t_start"])} - {fmt_ts(a["t_end"])} ({a["t_end"] - a["t_start"]:.1f}s)</span>
        </div>
        <div class="meta">
          <span class="pill">W{_e(a.get("idx"))}</span>
          <span class="pill">Tx: {_h(a.get("transaction_behavior") or "unclear")}</span>
          <span class="pill">Max people: {_e(tel.get("max_simultaneous_people", 1))}</span>
        </div>
      </div>
      <div class="summary">{_e(a.get("reasoning"))}</div>
      <div class="badges">{cats}{kins}</div>
      <div class="thumbs">{_thumbs(a.get("snapshots") or [], 4)}</div>
    </div>"""


def person_card(rank: int, p: dict) -> str:
    """p: clip_name, track_no, t_start, t_end, visibility, spectral, summary, attrs, flags, risk_level,
    risk_score, keyframes [(pts, path)], optional score + parts (search hits)."""
    a = p.get("attrs") or {}
    acc = "".join(f'<span class="badge acc">{_h(x)}</span>' for x in a.get("accessories") or [])
    car = "".join(f'<span class="badge car">{_h(x)}</span>' for x in a.get("carried_objects") or [])
    ind = "".join(f'<span class="badge ind">{_h(x)}</span>' for x in a.get("indian_attire") or [])
    flg = "".join(f'<span class="badge warn">{_h(x)}</span>' for x in p.get("flags") or [])
    if not (acc or car or ind):
        acc = '<span class="badge none">no accessories detected</span>'
    conceal = a.get("face_concealment") or "none"
    conceal_pill = f'<span class="pill warn-pill">conceal: {_h(conceal)}</span>' if conceal != "none" else ""
    score = p.get("risk_score") or 0
    lvl = str(p.get("risk_level") or "normal").lower()
    risk_pill = f'<span class="risk-pill {_e(lvl)}">risk {_e(score)}</span>' if score >= ALERT_MIN_SCORE else ""
    score_line = ""
    if "score" in p:
        parts = p.get("parts") or {}
        bits = " | ".join(f"{_h(k)} {v:.2f}" for k, v in parts.items() if isinstance(v, (int, float)))
        score_line = f'<div class="score">Score: <b>{p["score"]:.3f}</b> ({bits})</div>'
    upper = " ".join(x for x in [_h(a.get("upper_color")), _h(a.get("upper_type"))] if x)
    if a.get("upper_pattern") or a.get("sleeve_length"):
        upper += f" ({_h(a.get('upper_pattern'))}{', ' if a.get('upper_pattern') and a.get('sleeve_length') else ''}"
        upper += f"{_h(a.get('sleeve_length'))}{' sleeve' if a.get('sleeve_length') else ''})"
    lower = " ".join(x for x in [_h(a.get("lower_color")), _h(a.get("lower_type"))] if x)
    details = [f"<span><b>Upper:</b> {upper or '-'}</span>", f"<span><b>Lower:</b> {lower or '-'}</span>"]
    if a.get("visible_text"):
        details.append(f"<span><b>Text/Logo:</b> {_e(a['visible_text'])}</span>")
    if a.get("identifying_details"):
        details.append(f"<span><b>ID details:</b> {_e(a['identifying_details'])}</span>")
    return f"""
    <div class="card">
      <div class="card-head">
        <div>
          <span class="rank">#{rank}</span>
          {risk_pill}
          <span class="vid">{_e(p.get("clip_name"))}</span>
          <span class="ts">{fmt_ts(p["t_start"])} - {fmt_ts(p["t_end"])} ({p["t_start"]:.1f}s .. {p["t_end"]:.1f}s)</span>
        </div>
        <div class="meta">
          {conceal_pill}
          <span class="pill">person #{_e(p.get("track_no"))}</span>
          <span class="pill">{_h(p.get("visibility") or "?")}</span>
          <span class="pill">{_h(p.get("spectral") or "?")}</span>
        </div>
      </div>
      {score_line}
      <div class="summary">{_e(p.get("summary") or "")}</div>
      <div class="details">{"".join(details)}</div>
      <div class="badges">{acc}{car}{ind}{flg}</div>
      <div class="thumbs">{_thumbs(p.get("keyframes") or [], 4)}</div>
    </div>"""


CSS = """
  body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }
  h1 { margin: 0 0 6px; font-size: 22px; color: #38bdf8; }
  .sec-title { margin: 18px 0 10px; font-size: 17px; color: #f87171; }
  .sub { color: #94a3b8; margin-bottom: 20px; font-size: 14px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; }
  .card.susp.critical { border-color: #ef4444; background: #2a161b; }
  .card.susp.high { border-color: #f97316; background: #291c15; }
  .card.susp.medium { border-color: #eab308; background: #262214; }
  .card-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  .rank { background: #0284c7; color: #fff; font-weight: 700; padding: 2px 8px; border-radius: 6px; margin-right: 8px; }
  .risk-pill { font-weight: 700; font-size: 11px; padding: 2px 8px; border-radius: 6px; margin-right: 6px; color: #fff;
               text-transform: uppercase; }
  .risk-pill.critical { background: #dc2626; }
  .risk-pill.high { background: #ea580c; }
  .risk-pill.medium { background: #ca8a04; }
  .risk-pill.low, .risk-pill.normal { background: #475569; }
  .vid { font-weight: 700; font-size: 15px; color: #f8fafc; }
  .ts { color: #4ade80; font-weight: 600; margin-left: 10px; }
  .pill { background: #334155; color: #cbd5e1; padding: 2px 8px; border-radius: 999px; font-size: 12px; margin-left: 4px; }
  .warn-pill { background: #991b1b; color: #fecaca; }
  .score { margin-top: 8px; font-size: 13px; color: #fbbf24; }
  .summary { margin-top: 8px; font-size: 14px; color: #f1f5f9; }
  .details { margin-top: 6px; font-size: 13px; color: #cbd5e1; display: flex; gap: 20px; flex-wrap: wrap; }
  .badges { margin-top: 8px; display: flex; gap: 6px; flex-wrap: wrap; }
  .badge { padding: 2px 8px; border-radius: 6px; font-size: 12px; }
  .badge.acc { background: #7c3aed; color: #fff; }
  .badge.car { background: #0d9488; color: #fff; }
  .badge.ind { background: #d97706; color: #fff; }
  .badge.warn { background: #b91c1c; color: #fff; }
  .badge.kin { background: #0369a1; color: #fff; }
  .badge.none { background: #334155; color: #94a3b8; }
  .thumbs { margin-top: 10px; display: flex; gap: 10px; flex-wrap: wrap; }
  .thumb { background: #0f172a; padding: 4px; border-radius: 6px; text-align: center; }
  .thumb img { height: 150px; border-radius: 4px; display: block; }
  .cap { font-size: 11px; color: #94a3b8; margin-top: 3px; }
"""


def render(title: str, people: list[dict], alerts: list[dict] | None = None, query: str | None = None) -> str:
    flagged = sorted(
        [a for a in alerts or [] if a.get("is_suspicious") or (a.get("risk_score") or 0) >= ALERT_MIN_SCORE],
        key=lambda a: -(a.get("risk_score") or 0),
    )
    alerts_html = ""
    if flagged:
        alerts_html = (
            f'<h2 class="sec-title">Suspicious behaviour &amp; transaction alerts ({len(flagged)})</h2>'
            + "".join(alert_card(a) for a in flagged)
        )
    people_html = "".join(person_card(i, p) for i, p in enumerate(people, 1))
    people_sec = ""
    if people or alerts is None:
        people_sec = (
            f'<h2 class="sec-title" style="color:#38bdf8;">People &amp; clothing/accessories ({len(people)})</h2>'
            + (people_html or "<p>No matching people found.</p>")
        )
    sub = f"Query: <b>{_e(query)}</b> · " if query else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{_e(title)}</title>
<style>{CSS}</style>
</head>
<body>
  <h1>{_e(title)}</h1>
  <div class="sub">{sub}People: {len(people)} · Alerts: {len(flagged)} · Generated {datetime.now():%Y-%m-%d %H:%M:%S}</div>
  {alerts_html}
  {people_sec}
</body>
</html>"""


def write(path: Path, html: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
