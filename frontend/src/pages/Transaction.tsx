import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { fmtErr, get, mediaUrl, post } from "../api/client";
import type { CandidateOut, ClipOut, JobOut, PersonOut, Timeline, TrackSamplesOut, TxnOut } from "../api/types";
import { useAuth } from "../auth";
import { AttrChips, KeyframeStrip, RiskBadge } from "../components/appearance";
import { AuthImg, fmtTime, StatusChip } from "../components/face";
import { JobToasts, useJob } from "../components/jobs";
import { Badge, Button, Card, cn, Details, Dialog, Empty, ErrorBox, Input, KV, Label, PageHeader, Progress, Spinner } from "../components/ui";
import { CaseFrame, type Hint } from "../components/workflow";
import { useI18n, type TranslationKey } from "../i18n";
import { cssColor, OVERLAY_BOX } from "../theme";

function VideoPlayer({ clip, seekTo, samples, onTime }: { clip: ClipOut; seekTo: { t: number; n: number } | null; samples?: TrackSamplesOut; onTime: (t: number) => void }) {
  const { t: tr } = useI18n();
  const v = useRef<HTMLVideoElement>(null);
  const [t, setT] = useState(0);
  const start = Number((clip.probe as any)?.analysis_start_time || 0);
  const W = Number((clip.probe as any)?.analysis_width || 1920);
  const H = Number((clip.probe as any)?.analysis_height || 1080);
  useEffect(() => {
    if (seekTo && v.current) {
      v.current.currentTime = Math.max(0, seekTo.t - start);
      v.current.pause();
    }
  }, [seekTo, start]);
  let box: number[] | null = null;
  if (samples?.pts.length) {
    const pts = t + start;
    let best = -1;
    let bd = 1e9;
    samples.pts.forEach((p, i) => {
      const d = Math.abs(p - pts);
      if (d < bd) {
        bd = d;
        best = i;
      }
    });
    if (best >= 0 && bd < 0.5) box = samples.bbox[best];
  }
  return (
    <div className="relative w-full overflow-hidden rounded-control bg-black" style={{ aspectRatio: `${W} / ${H}` }}>
      <video
        ref={v}
        src={mediaUrl(clip.proxy_url)}
        controls
        preload="metadata"
        className="absolute inset-0 h-full w-full"
        onTimeUpdate={(e) => {
          const ct = (e.target as HTMLVideoElement).currentTime;
          setT(ct);
          onTime(ct + start);
        }}
        onSeeked={(e) => setT((e.target as HTMLVideoElement).currentTime)}
      />
      {box && (
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-[calc(100%-40px)] w-full">
          <rect x={box[0]} y={box[1]} width={box[2] - box[0]} height={box[3] - box[1]} fill="none" style={{ stroke: OVERLAY_BOX }} strokeWidth={W / 300} />
          <text x={box[0] + 6} y={box[1] + W / 50} style={{ fill: OVERLAY_BOX }} fontSize={W / 55}>
            {tr("personLower")} {samples!.track_no}
          </text>
        </svg>
      )}
    </div>
  );
}

function TrackTimeline({ tl, txn, cands, selected, onSelect, now, onSeek }: { tl: Timeline; txn: TxnOut; cands: CandidateOut[]; selected?: number; onSelect: (id: number) => void; now: number; onSeek: (t: number) => void }) {
  const { t } = useI18n();
  const canvas = useRef<HTMLCanvasElement>(null);
  const tp = txn.t_txn_pts ?? 0;
  const dur = tl.duration || Math.max(...tl.tracks.map((x) => x.t_end), 1);
  const w0 = Math.max(0, tp - txn.window_before_s);
  const w1 = Math.min(dur, tp + txn.window_after_s);
  const pad = Math.max(1, (w1 - w0) * 0.05);
  const [lo, hi] = w1 > w0 ? [Math.max(0, w0 - pad), Math.min(dur, w1 + pad)] : [0, dur];
  const candIds = new Set(cands.map((c) => c.track_id));
  const rank = new Map(cands.map((c) => [c.track_id, c.rank]));
  const rows = [...tl.tracks].sort((a, b) => Number(candIds.has(b.track_id)) - Number(candIds.has(a.track_id)) || a.t_start - b.t_start).slice(0, 40);
  const TOP = 26;
  const RH = 24;
  const LEFT = 92;
  const RIGHT = 12;
  const height = TOP + rows.length * RH + 6;
  const faceWord = t("faceLower");
  const personWord = t("personLower");
  const txnWord = t("canvasTransactionLabel");
  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const col = {
      accent: cssColor("--color-accent"),
      accentMid: cssColor("--color-accent-mid"),
      accentSoft: cssColor("--color-accent-soft"),
      line: cssColor("--color-line"),
      raised: cssColor("--color-raised"),
      surface: cssColor("--color-surface"),
      fg: cssColor("--color-fg"),
      muted: cssColor("--color-muted"),
      warn: cssColor("--color-warn"),
      font: cssColor("--font-sans"),
    };
    const dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth;
    c.width = w * dpr;
    c.height = height * dpr;
    const g = c.getContext("2d")!;
    g.scale(dpr, dpr);
    const x = (s: number) => LEFT + ((Math.min(Math.max(s, lo), hi) - lo) / (hi - lo)) * (w - LEFT - RIGHT);
    const rr = (x0: number, y0: number, w0_: number, h: number, r: number) => {
      g.beginPath();
      g.roundRect(x0, y0, Math.max(w0_, 1), h, Math.min(r, Math.max(w0_, 1) / 2, h / 2));
      g.fill();
    };
    g.clearRect(0, 0, w, height);

    rows.forEach((r, i) => {
      const y = TOP + i * RH;
      if (r.track_id === selected) {
        g.fillStyle = col.raised;
        g.fillRect(0, y, w, RH);
      } else if (i % 2 === 1) {
        g.fillStyle = col.raised;
        g.globalAlpha = 0.4;
        g.fillRect(0, y, w, RH);
        g.globalAlpha = 1;
      }
    });

    g.fillStyle = col.accentSoft;
    g.globalAlpha = 0.35;
    g.fillRect(x(tp - txn.window_before_s), TOP, x(tp + txn.window_after_s) - x(tp - txn.window_before_s), height - TOP);
    g.globalAlpha = 1;

    const span = hi - lo;
    const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600];
    const step = steps.find((s) => span / s <= 8) ?? 3600;
    g.font = `11px ${col.font}`;
    g.textBaseline = "middle";
    g.textAlign = "center";
    g.strokeStyle = col.line;
    g.lineWidth = 1;
    for (let s = Math.ceil(lo / step) * step; s <= hi; s += step) {
      const px = Math.round(x(s)) + 0.5;
      g.beginPath();
      g.moveTo(px, TOP - 4);
      g.lineTo(px, height);
      g.globalAlpha = 0.5;
      g.stroke();
      g.globalAlpha = 1;
      g.fillStyle = col.muted;
      g.fillText(fmtTime(s), px, 9);
    }
    g.textAlign = "left";

    rows.forEach((r, i) => {
      const y = TOP + i * RH;
      const sel = r.track_id === selected;
      const isCand = candIds.has(r.track_id);
      g.fillStyle = sel || isCand ? col.fg : col.muted;
      g.globalAlpha = sel || isCand ? 1 : 0.7;
      g.font = `${sel ? "600 " : ""}12px ${col.font}`;
      g.fillText(`${r.source === "face" ? faceWord : personWord} ${r.track_no}`, 10, y + RH / 2);
      const rk = rank.get(r.track_id);
      if (rk) {
        g.font = `600 10px ${col.font}`;
        g.fillStyle = col.accent;
        g.textAlign = "right";
        g.fillText(`#${rk}`, LEFT - 8, y + RH / 2);
        g.textAlign = "left";
      }
      g.globalAlpha = 1;
      g.fillStyle = col.accentMid;
      g.globalAlpha = 0.55;
      rr(x(r.t_start), y + RH / 2 - 2, x(r.t_end) - x(r.t_start), 4, 2);
      g.globalAlpha = 1;
      g.fillStyle = sel ? col.accent : col.accentMid;
      r.near.forEach(([a, b]) => rr(x(a), y + 5, x(b) - x(a), RH - 10, 3));
    });

    g.strokeStyle = col.warn;
    g.lineWidth = 2;
    g.beginPath();
    g.moveTo(x(tp), TOP - 2);
    g.lineTo(x(tp), height);
    g.stroke();
    g.font = `600 10px ${col.font}`;
    const lw = g.measureText(txnWord).width + 10;
    const lx = Math.min(x(tp) + 4, w - RIGHT - lw);
    g.fillStyle = col.warn;
    rr(lx, TOP + 2, lw, 15, 7);
    g.fillStyle = col.surface;
    g.fillText(txnWord, lx + 5, TOP + 10);

    if (now >= lo && now <= hi) {
      g.strokeStyle = col.fg;
      g.lineWidth = 1.5;
      g.beginPath();
      g.moveTo(x(now), TOP - 8);
      g.lineTo(x(now), height);
      g.stroke();
      g.fillStyle = col.fg;
      g.beginPath();
      g.moveTo(x(now) - 4, TOP - 12);
      g.lineTo(x(now) + 4, TOP - 12);
      g.lineTo(x(now), TOP - 6);
      g.fill();
    }
  }, [tl, txn, cands, selected, now, lo, hi, dur, tp, height, rows, rank, candIds, faceWord, personWord, txnWord]);
  return (
    <div>
      <canvas
        ref={canvas}
        style={{ width: "100%", height }}
        className="cursor-pointer"
        onClick={(e) => {
          const r = (e.target as HTMLCanvasElement).getBoundingClientRect();
          const s = lo + ((e.clientX - r.left - LEFT) / (r.width - LEFT - RIGHT)) * (hi - lo);
          const row = Math.floor((e.clientY - r.top - TOP) / RH);
          if (rows[row] && e.clientX - r.left < LEFT) onSelect(rows[row].track_id);
          else onSeek(Math.max(0, Math.min(dur, s)));
        }}
      />
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-muted">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-4 rounded-sm bg-accent-soft/60" />
          {t("legendTxnWindow", { before: txn.window_before_s, after: txn.window_after_s })}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-4 rounded-sm bg-accent-mid" />
          {t("legendNearMachine")}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-4 rounded-sm bg-accent-mid/60" />
          {t("legendVisible")}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-3 w-0.5 bg-warn" />
          {t("legendTxn")}
        </span>
        <span className="ml-auto">{t("legendHelp")}</span>
      </div>
    </div>
  );
}

function ConfirmDialog({ open, onClose, txn, cand }: { open: boolean; onClose: () => void; txn: TxnOut; cand?: CandidateOut }) {
  const { t } = useI18n();
  const [note, setNote] = useState("");
  const [jobId, setJobId] = useState<number | null>(null);
  const job = useJob(jobId);
  const qc = useQueryClient();
  const nav = useNavigate();
  const m = useMutation({
    mutationFn: () => post<JobOut>(`/transactions/${txn.id}/confirm`, { track_id: cand!.track_id, note }),
    onSuccess: (j) => {
      setJobId(j.id);
      qc.invalidateQueries({ queryKey: ["txn", txn.id] });
    },
  });
  useEffect(() => {
    if (job.data?.status === "done" && cand) nav(`/tracks/${cand.track_id}/faces`);
  }, [job.data?.status, cand, nav]);
  return (
    <Dialog open={open} onClose={onClose} title={t("confirmDialogTitle")}>
      {cand && (
        <div className="space-y-4 text-sm">
          <p>{t("confirmDialogBody", { no: cand.track_no, ref: txn.txn_ref || txn.id })}</p>
          <div>
            <Label>{t("reasonNoteLabel")}</Label>
            <Input value={note} onChange={(e) => setNote(e.target.value)} placeholder={t("reasonNotePlaceholder")} />
          </div>
          {m.error && <ErrorBox error={fmtErr(m.error)} />}
          {job.data && (
            <div>
              <div className="mb-1 text-xs text-muted">
                {job.data.status}: {job.data.message}
              </div>
              <Progress value={job.data.progress} />
              {job.data.status === "failed" && <ErrorBox error={job.data.message} />}
            </div>
          )}
          <div className="flex justify-end gap-2">
            <Button variant="ghost" onClick={onClose}>
              {t("close")}
            </Button>
            <Button onClick={() => m.mutate()} disabled={m.isPending || !!jobId}>
              {t("confirmAndExtractBtn")}
            </Button>
          </div>
        </div>
      )}
    </Dialog>
  );
}

function txnHint(txn: TxnOut, cands: CandidateOut[] | undefined, t: (k: TranslationKey) => string): Hint {
  if (txn.chosen_track_id) return { text: t("txnHintReviewFaces"), action: { label: t("txnHintReviewFacesBtn"), to: `/tracks/${txn.chosen_track_id}/faces` } };
  if (txn.status === "pending") return { text: t("txnHintPending") };
  if (cands && !cands.length) return { text: t("txnHintNoCands") };
  return { text: t("txnHintPick") };
}

export default function TransactionPage() {
  const { id = "" } = useParams();
  const { can } = useAuth();
  const { t } = useI18n();
  const txnQ = useQuery({ queryKey: ["txn", Number(id)], queryFn: () => get<TxnOut>(`/transactions/${id}`), refetchInterval: 3000 });
  const clipId = txnQ.data?.clip_id;
  const clipQ = useQuery({ queryKey: ["clip", clipId], queryFn: () => get<ClipOut>(`/clips/${clipId}`), enabled: !!clipId });
  const cands = useQuery({ queryKey: ["cands", id, txnQ.data?.status], queryFn: () => get<CandidateOut[]>(`/transactions/${id}/candidates`), enabled: !!txnQ.data });
  const tl = useQuery({ queryKey: ["timeline", clipId], queryFn: () => get<Timeline>(`/clips/${clipId}/timeline`), enabled: !!clipId });
  const [sel, setSel] = useState<number | undefined>();
  const [seek, setSeek] = useState<{ t: number; n: number } | null>(null);
  const [now, setNow] = useState(0);
  const [confirm, setConfirm] = useState(false);
  const samples = useQuery({ queryKey: ["samples", sel], queryFn: () => get<TrackSamplesOut>(`/tracks/${sel}/samples`), enabled: !!sel });
  const selProfile = useQuery({ queryKey: ["track-profile", sel], queryFn: () => get<PersonOut>(`/tracks/${sel}/profile`), retry: false, enabled: !!sel });
  useEffect(() => {
    if (!sel && cands.data?.length) setSel(cands.data[0].track_id);
  }, [cands.data, sel]);
  if (txnQ.isLoading || !txnQ.data) return <Spinner />;
  const txn = txnQ.data;
  const clip = clipQ.data;
  const cand = cands.data?.find((c) => c.track_id === sel);
  const go = (ts: number) => setSeek({ t: ts, n: Date.now() });
  return (
    <CaseFrame caseId={txn.case_id} current={4} hint={txnHint(txn, cands.data, t)}>
      <PageHeader
        title={
          <>
            {t("pickCustomerTitle")} <StatusChip status={txn.status} />
          </>
        }
        description={t("pickCustomerDesc")}
        meta={
          <div className="space-y-1">
            <div className="flex flex-wrap gap-x-4 gap-y-1">
              <span>
                <span className="text-muted">{t("txnLabel")} </span>
                <span className="font-mono">{txn.txn_ref || `#${txn.id}`}</span>
              </span>
              <span>
                <span className="text-muted">{t("journalTimeLabel")} </span>
                <span className="font-mono">{txn.txn_time_journal.replace("T", " ")}</span>
              </span>
              {txn.amount != null && (
                <span>
                  <span className="text-muted">{t("amountLabel")} </span>
                  <span className="font-mono">{txn.amount.toLocaleString()}</span>
                </span>
              )}
            </div>
            {(txn.notes as string[]).map((n, i) => (
              <div key={i} className="text-sm text-warn">
                {n}
              </div>
            ))}
            <Details>
              <KV
                items={[
                  [t("clipLabel"), txn.clip_name || txn.clip_id],
                  [t("videoTimeLabel"), fmtTime(txn.t_txn_pts)],
                  [t("windowLabel"), `−${txn.window_before_s} / +${txn.window_after_s} s`],
                ]}
              />
            </Details>
          </div>
        }
      />
      <div className="grid gap-4 xl:grid-cols-[3fr_2fr]">
        <div className="space-y-4">
          <Card title={t("videoCardTitle")}>{clip?.proxy_url ? <VideoPlayer clip={clip} seekTo={seek} samples={samples.data} onTime={setNow} /> : <Spinner />}</Card>
          <Card title={t("whoOnScreenTitle")} description={t("whoOnScreenDesc")}>
            {tl.data ? <TrackTimeline tl={tl.data} txn={txn} cands={cands.data || []} selected={sel} onSelect={setSel} now={now} onSeek={go} /> : <Spinner />}
          </Card>
        </div>
        <Card title={t("candidatesTitle")} description={t("candidatesDesc")}>
          {txn.status === "pending" && <Empty>{t("rankingCandidatesEmpty")}</Empty>}
          {cands.data && !cands.data.length && txn.status !== "pending" && <Empty>{t("noCandidateEmpty")}</Empty>}
          <div className="space-y-2">
            {(cands.data || []).map((c) => {
              const reasons = c.reasons as string[];
              const ambiguous = reasons.some((r) => r.startsWith("ambiguous"));
              return (
                <div
                  key={c.id}
                  role="button"
                  tabIndex={0}
                  aria-pressed={sel === c.track_id}
                  onClick={() => {
                    setSel(c.track_id);
                    go(c.best_view_pts);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      setSel(c.track_id);
                      go(c.best_view_pts);
                    }
                  }}
                  className={cn(
                    "flex cursor-pointer gap-3 rounded-control border p-2.5 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent",
                    sel === c.track_id ? "border-accent bg-raised" : "border-line hover:bg-raised/50",
                  )}
                >
                  <AuthImg path={c.thumb_url} className="h-28 w-24 shrink-0 rounded-control object-cover" />
                  <div className="min-w-0 flex-1 text-xs">
                    <div className="mb-1 flex flex-wrap items-center gap-2">
                      <span className="font-mono text-sm font-semibold text-accent">#{c.rank}</span>
                      <span className="text-sm">
                        {c.source === "face" ? t("faceTrackWord") : t("personWord")} {c.track_no}
                      </span>
                      {txn.chosen_track_id === c.track_id && <Badge tone="green">{t("confirmedBadge")}</Badge>}
                      {ambiguous && <Badge tone="amber">{t("ambiguousBadge")}</Badge>}
                    </div>
                    <div className="text-muted">
                      {t("onScreenWord")} <span className="font-mono">{fmtTime(c.t_start)}–{fmtTime(c.t_end)}</span> · {t("bestViewWord")} <span className="font-mono">{fmtTime(c.best_view_pts)}</span>
                    </div>
                    <Details label={t("scoreWord")} className="mt-1">
                      <div className="mb-2 font-mono">
                        {t("scoreWord")} {c.score.toFixed(3)}
                      </div>
                      {Object.entries(c.parts).map(([k, v]) => (
                        <div key={k} className="flex items-center gap-2">
                          <span className="w-16 font-mono text-muted">{k}</span>
                          <div className="h-1.5 flex-1 rounded-full bg-raised">
                            <div className="h-full rounded-full bg-accent" style={{ width: `${Number(v) * 100}%` }} />
                          </div>
                          <span className="w-8 text-right font-mono tabular-nums">{Number(v).toFixed(2)}</span>
                        </div>
                      ))}
                      <ul className="mt-2 list-disc pl-4 text-muted">
                        {reasons.map((r, i) => (
                          <li key={i} className={r.startsWith("ambiguous") ? "text-warn" : ""}>
                            {r}
                          </li>
                        ))}
                      </ul>
                    </Details>
                  </div>
                </div>
              );
            })}
          </div>
          {selProfile.data && (
            <div className="mt-4 space-y-2 rounded-control border border-line bg-bg p-3">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="font-mono uppercase tracking-wide text-muted">{t("appearanceProfileTitle")}</span>
                <RiskBadge level={selProfile.data.risk_level} score={selProfile.data.risk_score} />
              </div>
              {selProfile.data.summary && <p className="text-xs text-fg">{selProfile.data.summary}</p>}
              <AttrChips attrs={selProfile.data.attrs} flags={selProfile.data.flags} />
              <KeyframeStrip keyframes={selProfile.data.keyframes || []} sizeClass="h-20 w-14" />
            </div>
          )}
          {can("investigator") && cand && (
            <div className="mt-4 flex justify-end">
              <Button onClick={() => setConfirm(true)}>{t("confirmPersonBtn", { no: cand.track_no })}</Button>
            </div>
          )}
        </Card>
      </div>
      <ConfirmDialog open={confirm} onClose={() => setConfirm(false)} txn={txn} cand={cand} />
      <JobToasts caseId={txn.case_id} />
    </CaseFrame>
  );
}
