"""CLI entrypoint for ATM CCTV People Extraction, High-Recall Qwen3 Clothing/Accessories & Suspicion Pipeline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .clothing import SigLIP2Profiler, analyze_tracklet_clothing, merge_vlm_into_dna
from .config import PipelineConfig, RAW_VIDEOS_ROOT, REPORTS_DIR
from .episodes import PersonDetector, extract_people_episodes
from .ingest import probe_video
from .storage import ForensicStore, fuse_episode_suspicion, generate_html_report, search_clothing
from .tracking import PoseEstimator, track_video_episodes
from .vlm import Qwen3VLServer, release_torch_vram

app = typer.Typer(help="ATM CCTV People Extraction, High-Recall Clothing/Accessories & Suspicious Activity Pipeline")
console = Console()


def _resolve_videos(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    exts = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".mpg", ".mpeg", ".264"}
    for p_str in paths:
        p = Path(p_str)
        if not p.exists():
            p = RAW_VIDEOS_ROOT / p_str
        if p.is_dir():
            for fp in sorted(p.rglob("*")):
                if fp.suffix.lower() in exts:
                    out.append(fp)
        elif p.exists():
            out.append(p)
        else:
            console.print(f"[red]Warning: Path not found: {p_str}[/red]")
    return out


@app.command("extract-episodes")
def cmd_extract_episodes(
    videos: list[str] = typer.Argument(..., help="Video paths, filenames relative to raw_videos, or directories"),
    backend: str = typer.Option("yolo26_pose", help="Detector backend: yolo26_pose (fastest+pose), yolo26, or rfdetr"),
    sample_fps: float = typer.Option(2.0, help="Pass-1 sampling fps"),
    save_db: bool = typer.Option(True, help="Save video & episode timestamps to SQLite"),
    json_out: Optional[Path] = typer.Option(None, help="Optional JSON output path"),
):
    """Stage 0-2: Probe video, compute SHA-256, and extract active people-present clip timestamps."""
    vpaths = _resolve_videos(videos)
    if not vpaths:
        raise typer.Exit(1)

    cfg = PipelineConfig(detector_backend=backend, pass1_sample_fps=sample_fps)
    detector = PersonDetector(backend=cfg.detector_backend, conf_thresh=cfg.person_conf_thresh, device=cfg.device)
    store = ForensicStore() if save_db else None

    all_records = []
    table = Table(title="Extracted People Episodes (Pass 1)")
    table.add_column("Video", style="cyan", overflow="fold")
    table.add_column("Dur(s)", justify="right")
    table.add_column("Mode", style="magenta")
    table.add_column("Episode", style="green", overflow="fold")
    table.add_column("Timestamps(s)", style="bold green")
    table.add_column("MaxPpl", justify="right")
    table.add_column("Speed", justify="right")

    for vp in vpaths:
        probe = probe_video(vp)
        res = extract_people_episodes(probe, cfg=cfg, detector=detector)
        if store:
            store.save_video_and_episodes(res)

        all_records.append(
            {
                "video_name": probe.filename,
                "video_path": probe.path,
                "sha256": probe.sha256,
                "duration_sec": probe.duration_sec,
                "codec": probe.codec,
                "resolution": f"{probe.width}x{probe.height}",
                "r_fps": probe.r_fps,
                "avg_fps": probe.avg_fps,
                "is_vfr_anomalous": probe.is_vfr_anomalous,
                "spectral_mode": probe.spectral_mode,
                "burned_in_clock_sample": probe.burned_in_clock_sample,
                "elapsed_sec": res.elapsed_sec,
                "realtime_speedup": res.realtime_speedup,
                "episodes": [
                    {
                        "episode_id": e.episode_id,
                        "start_sec": e.start_sec,
                        "end_sec": e.end_sec,
                        "duration_sec": e.duration_sec,
                        "max_people": e.max_people,
                        "avg_conf": e.avg_conf,
                    }
                    for e in res.episodes
                ],
                "tamper_events": [vars(t) for t in res.tamper_events],
            }
        )

        if not res.episodes:
            table.add_row(probe.filename, f"{probe.duration_sec:.1f}", probe.spectral_mode, "(no people)", "-", "0", f"{res.realtime_speedup:.1f}x")
        else:
            for ep in res.episodes:
                table.add_row(
                    probe.filename,
                    f"{probe.duration_sec:.1f}",
                    probe.spectral_mode,
                    ep.episode_id,
                    f"{ep.start_sec:.2f}s - {ep.end_sec:.2f}s ({ep.duration_sec:.1f}s)",
                    str(ep.max_people),
                    f"{res.realtime_speedup:.1f}x",
                )

    console.print(table)
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
        console.print(f"Saved JSON report to [bold]{json_out}[/bold]")
    if store:
        store.close()


@app.command("index")
def cmd_index(
    videos: list[str] = typer.Argument(..., help="Video paths, filenames relative to raw_videos, or directories"),
    backend: str = typer.Option("yolo26_pose", help="Detector backend: yolo26_pose (fastest+pose), yolo26, or rfdetr"),
    vlm: str = typer.Option("4b", help="Tier-B Qwen3-VL engine: '4b' (fast parallel), '8b', or 'none'"),
    parallel_slots: int = typer.Option(2, help="Parallel llama-server slots (-np)"),
    report_path: Path = typer.Option(REPORTS_DIR / "indexed_tracks.html", help="HTML forensic dashboard path"),
):
    """Run fast Two-Tier pipeline: Pass-1 Episodes -> Seeked Pose Pass-2 -> SigLIP2 -> Parallel Qwen3-VL Clothing/Accessories & Suspicion Audit."""
    vpaths = _resolve_videos(videos)
    if not vpaths:
        raise typer.Exit(1)

    cfg = PipelineConfig(detector_backend=backend, vlm_parallel_slots=parallel_slots)
    detector = PersonDetector(backend=cfg.detector_backend, conf_thresh=cfg.person_conf_thresh, device=cfg.device)
    pose = PoseEstimator(device=cfg.device) if backend != "yolo26_pose" else None
    siglip = SigLIP2Profiler(device=cfg.device, use_fp16=cfg.use_fp16)
    store = ForensicStore()

    staged_tracks: list[tuple[dict, dict]] = []
    staged_episodes: list[dict] = []

    for vp in vpaths:
        console.print(f"[bold cyan]Processing[/bold cyan] {vp.name} ...")
        probe = probe_video(vp)
        mining = extract_people_episodes(probe, cfg=cfg, detector=detector)
        store.save_video_and_episodes(mining)
        console.print(
            f"  Pass-1: {len(mining.episodes)} episode(s) in {mining.elapsed_sec}s "
            f"({mining.realtime_speedup}x RT) | mode={probe.spectral_mode} | clock={probe.burned_in_clock_sample}"
        )
        if mining.tamper_events:
            console.print(f"  [bold red]Tamper alert:[/bold red] {len(mining.tamper_events)} event(s)")

        if not mining.episodes:
            continue

        ep_telemetry: dict = {}

        def _log_ep(ep, trks):
            beh = ep_telemetry.get(ep.episode_id)
            fl = f" | flags={beh.kinematic_flags}" if (beh and beh.kinematic_flags) else ""
            console.print(f"  Episode {ep.episode_id} [{ep.start_sec:.1f}s - {ep.end_sec:.1f}s]: {len(trks)} track(s){fl}")

        ep_tracks = track_video_episodes(
            mining.episodes,
            detector=detector,
            pose_estimator=pose,
            cfg=cfg,
            on_episode_done=_log_ep,
            telemetry_out=ep_telemetry,
        )
        for ep in mining.episodes:
            tracklets = ep_tracks.get(ep.episode_id, [])
            ep_dnas: list[dict] = []
            for trk in tracklets:
                res = analyze_tracklet_clothing(trk, siglip=siglip, cfg=cfg)
                staged_tracks.append((res["dna"], res["vectors"]))
                ep_dnas.append(res["dna"])
                if vlm.lower() == "none":
                    store.save_track_dna(res["dna"], res["vectors"])
            staged_episodes.append(
                {
                    "ep": ep,
                    "telemetry": ep_telemetry.get(ep.episode_id),
                    "dnas": ep_dnas,
                    "tampers": mining.tamper_events,
                }
            )

    suspicion_records: list[dict] = []

    if vlm.lower() in ("4b", "8b") and (staged_tracks or staged_episodes):
        console.print(
            f"\n[bold magenta]Tier-B Parallel Qwen3-VL-{vlm}[/bold magenta] "
            f"({len(staged_tracks)} tracks + {len(staged_episodes)} episode suspicion audits, slots={cfg.vlm_parallel_slots}) ..."
        )
        release_torch_vram(detector, siglip)

        with Qwen3VLServer(variant=vlm.lower(), parallel_slots=cfg.vlm_parallel_slots) as srv:
            # 1) High-recall clothing & accessories extraction (parallel)
            track_tasks = []
            task_to_idx = []
            for idx, (dna, _) in enumerate(staged_tracks):
                kfs = dna.get("keyframes") or []
                c1 = Path(kfs[0]["crop_path"]) if kfs and kfs[0].get("crop_path") else None
                c2 = Path(kfs[-1]["crop_path"]) if len(kfs) > 1 and kfs[-1].get("crop_path") else None
                if c1 and c1.exists():
                    track_tasks.append(
                        {
                            "crop_path": c1,
                            "second_crop_path": c2,
                            "spectral_mode": dna.get("spectral_mode", "RGB_VISIBLE"),
                            "visibility_tier": dna.get("visibility_tier", "FULL_BODY"),
                        }
                    )
                    task_to_idx.append(idx)

            vlm_track_outs = srv.profile_tracks_parallel(track_tasks) if track_tasks else []
            for t_i, v_out in zip(task_to_idx, vlm_track_outs):
                dna, vecs = staged_tracks[t_i]
                if v_out is not None:
                    merge_vlm_into_dna(dna, v_out)
                store.save_track_dna(dna, vecs)
                console.print(f"    -> [green]{dna['track_id']}[/green]: {dna['summary_text']}")

            # Save any track without valid crop
            saved_set = set(task_to_idx)
            for idx, (dna, vecs) in enumerate(staged_tracks):
                if idx not in saved_set:
                    store.save_track_dna(dna, vecs)

            # 2) Multi-frame episode suspicion & transaction risk audit (parallel)
            ep_tasks = []
            ep_task_idx = []
            for idx, se in enumerate(staged_episodes):
                ep = se["ep"]
                tel = se["telemetry"]
                snaps = (tel.scene_snapshot_paths if tel else []) or []
                if not snaps:
                    continue
                trk_sums = [f"{d['track_id']}: {d['summary_text']}" for d in se["dnas"][:4]]
                tel_str = (
                    f"max_simultaneous_people={tel.max_simultaneous_people}, "
                    f"multi_person_sec={tel.multi_person_duration_sec}, "
                    f"close_proximity_sec={tel.close_proximity_duration_sec}, "
                    f"min_dist_ratio={tel.min_pair_dist_ratio}, "
                    f"max_dwell_sec={tel.max_dwell_sec}, "
                    f"kinematic_flags={tel.kinematic_flags}, "
                    f"tamper_events={[t.reason for t in se['tampers']]}, "
                    f"subjects={trk_sums}"
                )
                ep_tasks.append(
                    {
                        "episode_id": ep.episode_id,
                        "duration_sec": ep.duration_sec,
                        "spectral_mode": ep.spectral_mode,
                        "snapshot_paths": snaps,
                        "telemetry_summary": tel_str,
                    }
                )
                ep_task_idx.append(idx)

            vlm_ep_outs = srv.audit_episodes_parallel(ep_tasks) if ep_tasks else []
            ep_out_map = {e_i: v_out for e_i, v_out in zip(ep_task_idx, vlm_ep_outs)}

            for idx, se in enumerate(staged_episodes):
                fused = fuse_episode_suspicion(
                    ep=se["ep"],
                    telemetry=se["telemetry"],
                    tracks_dna=se["dnas"],
                    tamper_events=se["tampers"],
                    vlm_audit=ep_out_map.get(idx),
                )
                store.save_episode_suspicion(fused)
                suspicion_records.append(fused)
    else:
        for se in staged_episodes:
            fused = fuse_episode_suspicion(
                ep=se["ep"],
                telemetry=se["telemetry"],
                tracks_dna=se["dnas"],
                tamper_events=se["tampers"],
                vlm_audit=None,
            )
            store.save_episode_suspicion(fused)
            suspicion_records.append(fused)

    flagged = [s for s in suspicion_records if s["is_suspicious"]]
    if flagged:
        stbl = Table(title=f"Suspicious Behaviour & Transaction Alerts ({len(flagged)}/{len(suspicion_records)} episodes)")
        stbl.add_column("Risk", style="bold red")
        stbl.add_column("Video", style="cyan", overflow="fold")
        stbl.add_column("Timestamps", style="green", no_wrap=True)
        stbl.add_column("Categories", style="yellow", overflow="fold")
        stbl.add_column("Tx Behavior")
        stbl.add_column("Reasoning", overflow="fold")
        for s in sorted(flagged, key=lambda x: x["risk_score"], reverse=True):
            stbl.add_row(
                f"{s['risk_level'].upper()} ({s['risk_score']})",
                s["video_name"],
                f"{s['start_sec']:.1f}s - {s['end_sec']:.1f}s",
                ", ".join(s["categories"]),
                s["transaction_behavior"],
                s["reasoning"],
            )
        console.print(stbl)
    else:
        console.print(f"[green]No high-risk suspicious episodes flagged across {len(suspicion_records)} episode(s).[/green]")

    indexed_cards = [d for d, _ in staged_tracks]
    html_file = generate_html_report(
        indexed_cards,
        title="ATM CCTV Forensic Analytics: Suspicion Alerts & High-Recall Clothing/Accessories",
        out_path=report_path,
        suspicious_episodes=suspicion_records,
    )
    console.print(f"\n[bold green]Indexed {len(indexed_cards)} person track(s) & audited {len(suspicion_records)} episode(s).[/bold green] Dashboard: {html_file}")
    store.close()


@app.command("search")
def cmd_search(
    query: str = typer.Argument(..., help="Natural language clothing/accessory/object query, e.g. 'blue tshirt', 'necklace', 'helmet'"),
    top_k: int = typer.Option(15, help="Max results to return"),
    color: Optional[str] = typer.Option(None, help="Optional explicit color filter"),
    garment: Optional[str] = typer.Option(None, help="Optional explicit garment filter"),
    accessory: Optional[str] = typer.Option(None, help="Optional explicit accessory/object filter"),
    suspicious_only: bool = typer.Option(False, help="Only return tracks linked to suspicious episodes"),
    report_path: Path = typer.Option(REPORTS_DIR / "search_results.html", help="HTML visual search report"),
):
    """Search indexed ATM videos by clothing, accessories & carried objects."""
    store = ForensicStore()
    siglip = SigLIP2Profiler(device="cuda", use_fp16=True)
    results = search_clothing(
        store,
        query=query,
        siglip=siglip,
        top_k=top_k,
        color_filter=color,
        garment_filter=garment,
        accessory_filter=accessory,
        suspicious_only=suspicious_only,
    )

    table = Table(title=f"Forensic Clothing & Accessory Search: '{query}'")
    table.add_column("#", justify="right")
    table.add_column("Score", justify="right", style="yellow")
    table.add_column("Risk", justify="right", style="red")
    table.add_column("Video Name", style="cyan", overflow="fold")
    table.add_column("Timestamps", style="green", no_wrap=True)
    table.add_column("Track", style="dim", overflow="fold")
    table.add_column("Summary", overflow="fold")

    for i, r in enumerate(results, 1):
        r_str = f"{r['risk_level']}({r['risk_score']})" if r.get("risk_score", 0) >= 38 else "-"
        table.add_row(
            str(i),
            f"{r['score']:.3f}",
            r_str,
            r["video_name"],
            f"{r['start_sec']:.1f}s - {r['end_sec']:.1f}s",
            r["track_id"],
            r["summary_text"],
        )
    console.print(table)

    html_file = generate_html_report(results, title="ATM Clothing & Accessory Forensic Search", out_path=report_path, query=query)
    console.print(f"Visual search report saved to: [bold]{html_file}[/bold]")
    store.close()


@app.command("list-suspicious")
def cmd_list_suspicious(
    min_score: int = typer.Option(35, help="Minimum risk score (0-100) to display"),
    report_path: Path = typer.Option(REPORTS_DIR / "suspicious_alerts.html", help="HTML visual alerts dashboard path"),
):
    """List all flagged suspicious ATM episodes & transactions from SQLite + generate visual dashboard."""
    store = ForensicStore()
    rows = store.conn.execute(
        "SELECT * FROM episode_suspicion WHERE risk_score >= ? ORDER BY risk_score DESC, video_name, start_sec",
        (min_score,),
    ).fetchall()
    susp_list = []
    table = Table(title=f"Flagged Suspicious Episodes (score >= {min_score}: {len(rows)})")
    table.add_column("Risk", style="bold red")
    table.add_column("Video Name", style="cyan", overflow="fold")
    table.add_column("Episode", style="dim")
    table.add_column("Timestamps", style="green", no_wrap=True)
    table.add_column("Categories", style="yellow", overflow="fold")
    table.add_column("Transaction", style="magenta")
    table.add_column("Reasoning", overflow="fold")

    for r in rows:
        cats = json.loads(r["categories_json"] or "[]")
        kins = json.loads(r["kinematic_flags_json"] or "[]")
        snaps = json.loads(r["snapshots_json"] or "[]")
        tel = json.loads(r["telemetry_json"] or "{}")
        susp_list.append(
            {
                "episode_id": r["episode_id"],
                "video_name": r["video_name"],
                "video_path": r["video_path"],
                "start_sec": r["start_sec"],
                "end_sec": r["end_sec"],
                "duration_sec": r["duration_sec"],
                "spectral_mode": r["spectral_mode"],
                "risk_score": r["risk_score"],
                "risk_level": r["risk_level"],
                "is_suspicious": bool(r["is_suspicious"]),
                "transaction_behavior": r["transaction_behavior"],
                "categories": cats,
                "kinematic_flags": kins,
                "snapshots": snaps,
                "telemetry": tel,
                "reasoning": r["reasoning"],
            }
        )
        table.add_row(
            f"{r['risk_level'].upper()} ({r['risk_score']})",
            r["video_name"],
            r["episode_id"],
            f"{r['start_sec']:.1f}s - {r['end_sec']:.1f}s",
            ", ".join(cats),
            r["transaction_behavior"] or "",
            r["reasoning"] or "",
        )
    console.print(table)
    html_file = generate_html_report([], title="ATM Suspicious Behaviour & Transaction Alerts", out_path=report_path, suspicious_episodes=susp_list)
    console.print(f"Suspicious alerts dashboard saved to: [bold]{html_file}[/bold]")
    store.close()


@app.command("list-episodes")
def cmd_list_episodes():
    """List all saved people-present clip timestamps from SQLite."""
    store = ForensicStore()
    rows = store.conn.execute(
        "SELECT video_name, episode_id, start_sec, end_sec, duration_sec, max_people, spectral_mode FROM episodes ORDER BY video_name, start_sec"
    ).fetchall()
    table = Table(title=f"Saved People Episodes ({len(rows)})")
    table.add_column("Video Name", style="cyan", overflow="fold")
    table.add_column("Episode ID", style="green", overflow="fold")
    table.add_column("Timestamps", style="bold green", no_wrap=True)
    table.add_column("Dur(s)", justify="right")
    table.add_column("MaxPpl", justify="right")
    table.add_column("Mode", style="magenta")
    for r in rows:
        table.add_row(
            r["video_name"],
            r["episode_id"],
            f"{r['start_sec']:.2f}s - {r['end_sec']:.2f}s",
            f"{r['duration_sec']:.1f}",
            str(r["max_people"]),
            r["spectral_mode"],
        )
    console.print(table)
    store.close()


@app.command("list-tracks")
def cmd_list_tracks():
    """List all indexed person tracks with clothing & accessory summaries."""
    store = ForensicStore()
    rows = store.conn.execute(
        "SELECT track_id, video_name, start_sec, end_sec, visibility_tier, spectral_mode, summary_text FROM tracks ORDER BY video_name, start_sec"
    ).fetchall()
    table = Table(title=f"Indexed Person Tracks ({len(rows)})")
    table.add_column("Track ID", style="dim", overflow="fold")
    table.add_column("Video Name", style="cyan", overflow="fold")
    table.add_column("Timestamps", style="green", no_wrap=True)
    table.add_column("Tier")
    table.add_column("Clothing & Accessories Summary", overflow="fold")
    for r in rows:
        table.add_row(
            r["track_id"],
            r["video_name"],
            f"{r['start_sec']:.1f}s - {r['end_sec']:.1f}s",
            r["visibility_tier"],
            r["summary_text"],
        )
    console.print(table)
    store.close()


if __name__ == "__main__":
    app()
