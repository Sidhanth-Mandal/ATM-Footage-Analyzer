import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { z } from "zod";
import { fmtErr, get, put, post } from "../api/client";
import type { AtmIn, AtmOut, ClipOut, EpisodeOut, JobOut, PersonOut, TxnOut } from "../api/types";
import { useAuth } from "../auth";
import { AttrChips, KeyframeStrip, RiskBadge } from "../components/appearance";
import { AuthImg, fmtTime, StatusChip } from "../components/face";
import { JobToasts } from "../components/jobs";
import { Badge, Button, buttonClass, Card, cn, Details, ErrorBox, Input, KV, Label, link, Mono, PageHeader, Section, Select, Spinner } from "../components/ui";
import { CaseFrame, type Hint } from "../components/workflow";
import { useI18n, type TranslationKey } from "../i18n";
import { ROI_COLOR } from "../theme";

type Pt = [number, number];
const ROI_NAMES = ["keypad", "cash_slot", "card_slot", "atm_zone"] as const;
const ROI_KEY: Record<string, TranslationKey> = {
  keypad: "roiKeypad",
  cash_slot: "roiCashSlot",
  card_slot: "roiCardSlot",
  atm_zone: "roiAtmZone",
  ocr: "roiOcr",
};

/** Frame image with SVG overlay for polygon ROIs (normalised coords) and the OCR rectangle. */
function RoiEditor({ clip, pts, rois, setRois, ocr, setOcr, editable }: {
  clip: ClipOut; pts: number; rois: Record<string, Pt[]>; setRois: (r: Record<string, Pt[]>) => void;
  ocr: number[] | null; setOcr: (r: number[] | null) => void; editable: boolean;
}) {
  const { t } = useI18n();
  const [active, setActive] = useState<string>("keypad");
  const [drag, setDrag] = useState<Pt | null>(null);
  const [cursor, setCursor] = useState<Pt | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  const p: any = clip.probe || {};
  const W = p.analysis_width || p.width || 16;
  const H = p.analysis_height || p.height || 9;

  const norm = (e: React.MouseEvent): Pt => {
    const r = svg.current!.getBoundingClientRect();
    return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
  };
  const onDown = (e: React.MouseEvent) => {
    if (!editable) return;
    const q = norm(e);
    if (active === "ocr") setDrag(q);
    else setRois({ ...rois, [active]: [...(rois[active] || []), q] });
  };
  const onUp = (e: React.MouseEvent) => {
    if (active === "ocr" && drag) {
      const q = norm(e);
      const r = [Math.min(drag[0], q[0]), Math.min(drag[1], q[1]), Math.max(drag[0], q[0]), Math.max(drag[1], q[1])];
      if (r[2] - r[0] > 0.01 && r[3] - r[1] > 0.005) setOcr(r);
      setDrag(null);
    }
  };
  // Text labels sit in a pixel-space overlay so they are not stretched by the 0-1 viewBox.
  const labels: { name: string; at: Pt }[] = [
    ...ROI_NAMES.filter((n) => rois[n]?.length).map((n) => ({ name: n, at: rois[n][0] })),
    ...(ocr ? [{ name: "ocr", at: [ocr[0], ocr[1]] as Pt }] : []),
  ];
  return (
    <div>
      {editable && (
        <div className="mb-3 flex flex-wrap items-center gap-1.5 text-xs">
          <span className="mr-1 font-mono uppercase tracking-wide text-muted">{t("drawLabel")}</span>
          {[...ROI_NAMES, "ocr"].map((n) => (
            <button
              key={n}
              onClick={() => setActive(n)}
              aria-pressed={active === n}
              className={cn(
                "rounded-control border px-2.5 py-1 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent",
                active === n ? "border-accent bg-accent/10 text-accent" : "border-line text-muted hover:bg-raised hover:text-fg",
              )}
            >
              <span className="mr-1.5 inline-block h-2 w-2 rounded-full ring-1 ring-line" style={{ background: ROI_COLOR[n] }} />
              {n === "ocr" ? t("roiOcrBtn") : t(ROI_KEY[n])}
              {n !== "ocr" && rois[n]?.length ? ` (${rois[n].length})` : ""}
            </button>
          ))}
          {active !== "ocr" && (
            <>
              <Button size="sm" variant="ghost" onClick={() => setRois({ ...rois, [active]: (rois[active] || []).slice(0, -1) })}>
                {t("undoPoint")}
              </Button>
              <Button size="sm" variant="ghost" onClick={() => setRois({ ...rois, [active]: [] })}>
                {t("clearRoi", { name: t(ROI_KEY[active]) })}
              </Button>
            </>
          )}
          {active === "ocr" && ocr && (
            <Button size="sm" variant="ghost" onClick={() => setOcr(null)}>
              {t("clearBox")}
            </Button>
          )}
        </div>
      )}
      <div className="relative w-full select-none overflow-hidden rounded-control bg-black" style={{ aspectRatio: `${W} / ${H}` }}>
        <AuthImg path={`/clips/${clip.id}/frame`} extra={{ pts: pts.toFixed(2), max_w: 1280 }} className="absolute inset-0 h-full w-full object-contain" draggable={false} />
        <svg
          ref={svg}
          viewBox="0 0 1 1"
          preserveAspectRatio="none"
          className={`absolute inset-0 h-full w-full ${editable ? "cursor-crosshair" : ""}`}
          onMouseDown={onDown}
          onMouseUp={onUp}
          onMouseMove={(e) => setCursor(norm(e))}
          onMouseLeave={() => setCursor(null)}
        >
          {ROI_NAMES.map((n) =>
            rois[n]?.length ? (
              <g key={n}>
                <polygon points={rois[n].map((q) => q.join(",")).join(" ")} style={{ fill: ROI_COLOR[n], stroke: ROI_COLOR[n] }} fillOpacity={0.18} strokeWidth={0.003} />
                {rois[n].map((q, i) => (
                  <circle key={i} cx={q[0]} cy={q[1]} r={0.004} style={{ fill: ROI_COLOR[n] }} />
                ))}
              </g>
            ) : null,
          )}
          {ocr && <rect x={ocr[0]} y={ocr[1]} width={ocr[2] - ocr[0]} height={ocr[3] - ocr[1]} fill="none" style={{ stroke: ROI_COLOR.ocr }} strokeWidth={0.003} strokeDasharray="0.01 0.005" />}
          {drag && cursor && (
            <rect x={Math.min(drag[0], cursor[0])} y={Math.min(drag[1], cursor[1])} width={Math.abs(cursor[0] - drag[0])} height={Math.abs(cursor[1] - drag[1])} fill="none" style={{ stroke: ROI_COLOR.ocr }} strokeWidth={0.003} />
          )}
        </svg>
        {labels.map((l) => (
          <span
            key={l.name}
            className="pointer-events-none absolute -translate-y-full rounded-sm bg-black/70 px-1 font-mono text-[10px]"
            style={{ left: `${l.at[0] * 100}%`, top: `${l.at[1] * 100}%`, color: ROI_COLOR[l.name] }}
          >
            {t(ROI_KEY[l.name])}
          </span>
        ))}
      </div>
    </div>
  );
}

function AtmPanel({ clip, atm, pts }: { clip: ClipOut; atm: AtmOut | undefined; pts: number }) {
  const { can } = useAuth();
  const { t } = useI18n();
  const qc = useQueryClient();
  const [rois, setRois] = useState<Record<string, Pt[]>>({});
  const [ocr, setOcr] = useState<number[] | null>(null);
  const [cam, setCam] = useState("fascia");
  const [msg, setMsg] = useState<string | null>(null);
  useEffect(() => {
    if (atm) {
      setRois((atm.rois as any) || {});
      setOcr(atm.ocr_roi || null);
      setCam(atm.camera_type);
    }
  }, [atm]);
  const save = useMutation({
    mutationFn: () => {
      const body: AtmIn = { atm_code: atm!.atm_code, location: atm!.location, camera_type: cam as any, rois: rois as any, ocr_roi: ocr, date_order: atm!.date_order as any, tz: atm!.tz, metadata_is_end: atm!.metadata_is_end };
      return put<AtmOut>(`/atms/${atm!.id}`, body);
    },
    onSuccess: () => {
      setMsg(t("atmSavedMsg"));
      qc.invalidateQueries({ queryKey: ["atms"] });
    },
    onError: (e) => setMsg(fmtErr(e)),
  });
  const runOcr = useMutation({
    mutationFn: () => put<ClipOut>(`/clips/${clip.id}/timemap`, { method: "ocr", roi: ocr }),
    onSuccess: () => {
      setMsg(t("ocrQueuedMsg"));
      qc.invalidateQueries({ queryKey: ["jobs", clip.case_id] });
    },
    onError: (e) => setMsg(fmtErr(e)),
  });
  const editable = !!atm && can("investigator");
  return (
    <Card
      title={atm ? t("roiAtmTitle", { code: atm.atm_code }) : t("roiDefaultTitle")}
      actions={
        editable && (
          <>
            <Select value={cam} onChange={(e) => setCam(e.target.value)}>
              <option value="fascia">{t("fasciaOption")}</option>
              <option value="lobby">{t("lobbyOption")}</option>
            </Select>
            <Button onClick={() => save.mutate()} disabled={save.isPending}>
              {t("saveAtmSetup")}
            </Button>
          </>
        )
      }
    >
      {!atm && <p className="mb-3 text-xs text-warn">{t("fasciaDefaultsWarn")}</p>}
      <RoiEditor clip={clip} pts={pts} rois={rois} setRois={setRois} ocr={ocr} setOcr={setOcr} editable={editable} />
      <div className="mt-3 flex flex-wrap items-center gap-3 text-xs">
        {editable && (
          <Button size="sm" variant="outline" onClick={() => runOcr.mutate()}>
            {ocr ? t("runOcrBtn") : t("autoDetectTimeBtn")}
          </Button>
        )}
        {msg && <span className="text-muted">{msg}</span>}
      </div>
      <Details label={t("howRegionsUsedLabel")} className="mt-2">
        <p className="text-muted">{t("howRegionsUsedDesc")}</p>
      </Details>
    </Card>
  );
}

function TimeMapPanel({ clip, tz }: { clip: ClipOut; tz: string }) {
  const { can } = useAuth();
  const { t } = useI18n();
  const qc = useQueryClient();
  const tm: any = clip.timemap;
  const [start, setStart] = useState("");
  const [offset, setOffset] = useState(String(clip.clock_offset_s));
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => setOffset(String(clip.clock_offset_s)), [clip.clock_offset_s]);
  const m = useMutation({
    mutationFn: (b: object) => put<ClipOut>(`/clips/${clip.id}/timemap`, b),
    onSuccess: () => {
      setErr(null);
      qc.invalidateQueries({ queryKey: ["clip", clip.id] });
      qc.invalidateQueries({ queryKey: ["jobs", clip.case_id] });
    },
    onError: (e) => setErr(fmtErr(e)),
  });
  const reads = (clip.timemap_reads || []) as any[];
  const method = tm ? (tm.method === "ocr" ? t("setByOcr") : tm.method === "manual" ? t("setManually") : t("setFromMethod", { method: tm.method })) : null;
  return (
    <Card title={t("videoTimeToBankTitle")} description={t("videoTimeToBankDesc")}>
      <div className="mb-4 flex flex-wrap items-center gap-3 text-sm">
        {method ? <Badge tone="green">{method}</Badge> : <Badge tone="amber">{t("notSetBadge")}</Badge>}
        <span className="text-muted">{t("clipStartsAt")}</span>
        <span className="font-mono">{clip.start_wall?.replace("T", " ") || "-"}</span>
      </div>
      {can("investigator") && (
        <div className={`grid gap-4 ${tm?.method === "ocr" ? "" : "sm:grid-cols-2"}`}>
          {tm?.method !== "ocr" && (
            <div>
              <Label hint={t("manualStartHint")}>{t("manualStartTime")}</Label>
              <div className="flex gap-2">
                <Input type="datetime-local" step="1" value={start} onChange={(e) => setStart(e.target.value)} />
                <Button disabled={!start || m.isPending} onClick={() => m.mutate({ method: "manual", start })}>
                  {t("setBtn")}
                </Button>
              </div>
            </div>
          )}
          <div>
            <Label hint={t("clockOffsetHint")}>{t("clockOffsetLabel")}</Label>
            <div className="flex gap-2">
              <Input type="number" step="0.1" value={offset} onChange={(e) => setOffset(e.target.value)} />
              <Button variant="outline" disabled={m.isPending || Number.isNaN(Number(offset))} onClick={() => m.mutate({ clock_offset_s: Number(offset) })}>
                {t("save")}
              </Button>
            </div>
            <p className="mt-1.5 text-[11px] text-muted">{t("clockOffsetExample")}</p>
          </div>
        </div>
      )}
      {err && <ErrorBox error={err} />}
      <Details className="mt-3">
        <KV
          items={[
            [t("methodLabel"), tm?.method || t("notSetWord")],
            [t("modelLabel"), tm ? <Mono>wall = {tm.a.toFixed(3)} + {tm.b.toFixed(6)} × pts</Mono> : "-"],
            [t("ocrInliersLabel"), tm ? `${tm.inliers} / ${tm.residual_s.toFixed(2)} s` : "-"],
            [t("notesLabel"), tm?.notes?.join("; ") || "-"],
            [t("timeZoneLabel"), tz],
          ]}
        />
        {!!reads.length && (
          <div className="mt-3">
            <div className="mb-1 font-mono text-[11px] uppercase tracking-wide text-muted">
              {t("ocrPreview", { parsed: reads.filter((r) => r.parsed).length, total: reads.length })}
            </div>
            <table className="w-full">
              <tbody>
                {reads.slice(0, 40).map((r, i) => (
                  <tr key={i} className="border-t border-line">
                    <td className="py-0.5 pr-2 font-mono">{fmtTime(r.pts)}</td>
                    <td className="pr-2 font-mono">{r.text || "∅"}</td>
                    <td className="pr-2 font-mono">{r.conf?.toFixed(2)}</td>
                    <td>{r.parsed || <span className="text-err">{t("unparsedWord")}</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Details>
    </Card>
  );
}

/** Default journal time: video clock at the first frame + 1 s, shifted to journal time by the clock offset. */
function defaultTxnTime(clip: ClipOut): string {
  const m = clip.start_wall?.match(/^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})/);
  if (!m) return "";
  const t = Date.parse(`${m[1]}T${m[2]}Z`) + (1 - (clip.clock_offset_s || 0)) * 1000;
  return Number.isNaN(t) ? "" : new Date(Math.round(t / 1000) * 1000).toISOString().slice(0, 19);
}

function TransactionForm({ clip }: { clip: ClipOut }) {
  const { t } = useI18n();
  const qc = useQueryClient();
  const [f, setF] = useState({ txn_ref: "", txn_time: defaultTxnTime(clip), amount: "", window_before_s: "90", window_after_s: "30" });
  const [err, setErr] = useState<string | null>(null);
  const touched = useRef(false);
  const defTime = defaultTxnTime(clip);
  useEffect(() => {
    if (!touched.current) setF((p) => ({ ...p, txn_time: defTime }));
  }, [defTime]);
  const txnSchema = z.object({
    txn_ref: z.string().max(64),
    txn_time: z.string().min(1, t("errJournalTimeReq")),
    amount: z.number().nonnegative().nullable(),
    window_before_s: z.number().min(0).max(3600),
    window_after_s: z.number().min(0).max(3600),
  });
  const m = useMutation({
    mutationFn: (b: object) => post<TxnOut[]>(`/clips/${clip.id}/transactions`, [b]),
    onSuccess: () => {
      touched.current = false;
      setF({ ...f, txn_ref: "", txn_time: defTime, amount: "" });
      setErr(null);
      qc.invalidateQueries({ queryKey: ["clip-txns", clip.id] });
      qc.invalidateQueries({ queryKey: ["jobs", clip.case_id] });
    },
    onError: (e) => setErr(fmtErr(e)),
  });
  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    const v = txnSchema.safeParse({
      txn_ref: f.txn_ref,
      txn_time: f.txn_time,
      amount: f.amount === "" ? null : Number(f.amount),
      window_before_s: Number(f.window_before_s),
      window_after_s: Number(f.window_after_s),
    });
    if (!v.success) return setErr(v.error.issues.map((i) => `${i.path.join(".")}: ${i.message}`).join("; "));
    m.mutate(v.data);
  };
  return (
    <form onSubmit={submit} className="grid grid-cols-2 gap-4 lg:grid-cols-6">
      <div>
        <Label>{t("referenceLabel")}</Label>
        <Input value={f.txn_ref} onChange={(e) => setF({ ...f, txn_ref: e.target.value })} placeholder={t("journalRefPlaceholder")} />
      </div>
      <div className="col-span-2">
        <Label hint={t("txnTimeHint")}>{t("txnTimeLabel")}</Label>
        <Input type="datetime-local" step="1" value={f.txn_time} onChange={(e) => { touched.current = true; setF({ ...f, txn_time: e.target.value }); }} />
      </div>
      <div>
        <Label>{t("amountLabel")}</Label>
        <Input type="number" step="0.01" value={f.amount} onChange={(e) => setF({ ...f, amount: e.target.value })} />
      </div>
      <div>
        <Label hint={t("secondsUnit")}>{t("windowBeforeLabel")}</Label>
        <Input type="number" value={f.window_before_s} onChange={(e) => setF({ ...f, window_before_s: e.target.value })} />
      </div>
      <div>
        <Label hint={t("secondsUnit")}>{t("windowAfterLabel")}</Label>
        <Input type="number" value={f.window_after_s} onChange={(e) => setF({ ...f, window_after_s: e.target.value })} />
      </div>
      <div className="col-span-2 flex items-center gap-3 lg:col-span-6">
        <Button disabled={m.isPending}>{t("addTxnAndRank")}</Button>
        {err && <span className="text-sm text-err">{err}</span>}
      </div>
    </form>
  );
}

function clipHint(clip: ClipOut, ready: boolean, txns: TxnOut[], t: (k: TranslationKey) => string): Hint {
  if (!ready) return { text: clip.error ? t("clipHintNotReadyError") : t("clipHintNotReadyWait") };
  if (!clip.timemap) return { text: t("clipHintNoTimemap") };
  if (clip.kind !== "transaction") return { text: t("clipHintGallery") };
  if (!txns.length) return { text: t("clipHintNoTxns") };
  const latest = [...txns].sort((a, b) => b.id - a.id)[0];
  return { text: t("clipHintNextPick"), action: { label: t("pickCustomerBtn"), to: `/transactions/${latest.id}` } };
}

export default function ClipSetup() {
  const { id = "" } = useParams();
  const { can } = useAuth();
  const { t } = useI18n();
  const qc = useQueryClient();
  const clipQ = useQuery({ queryKey: ["clip", id], queryFn: () => get<ClipOut>(`/clips/${id}`), refetchInterval: 3000 });
  const atms = useQuery({ queryKey: ["atms"], queryFn: () => get<AtmOut[]>("/atms") });
  const txns = useQuery({ queryKey: ["clip-txns", id], queryFn: () => get<TxnOut[]>(`/clips/${id}/transactions`), refetchInterval: 3000 });
  const peopleQ = useQuery({ queryKey: ["clip-people", id], queryFn: () => get<PersonOut[]>(`/clips/${id}/people`), refetchInterval: 5000 });
  const episodesQ = useQuery({ queryKey: ["clip-episodes", id], queryFn: () => get<EpisodeOut[]>(`/clips/${id}/episodes`), refetchInterval: 5000 });
  const redescribe = useMutation({
    mutationFn: () => post<JobOut>(`/clips/${id}/describe`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs", clipQ.data?.case_id] }),
  });
  const [pts, setPts] = useState(0);
  if (clipQ.isLoading) return <Spinner />;
  if (clipQ.error) return <ErrorBox error={clipQ.error} />;
  const clip = clipQ.data!;
  const atm = atms.data?.find((a) => a.id === clip.atm_id);
  const dur = Number((clip.probe as any)?.analysis_duration || (clip.probe as any)?.duration_s || 0);
  const ready = !!clip.analysis_sha256;
  return (
    <CaseFrame caseId={clip.case_id} current={clip.timemap ? 3 : 2} hint={clipHint(clip, ready, txns.data || [], t)}>
      <PageHeader
        title={
          <>
            <span className="break-all">{clip.orig_name}</span> <StatusChip status={clip.status} />
          </>
        }
        description={t("clipSetupDesc")}
        meta={
          <Details label={t("clipDetailsLabel")}>
            <KV
              items={[
                [t("origSha"), <Mono>{clip.orig_sha256}</Mono>],
                [t("analysisSha"), <Mono>{clip.analysis_sha256}</Mono>],
                [t("proxySha"), <Mono>{clip.proxy_sha256}</Mono>],
                [t("decisionsLabel"), ((clip.ingest as any)?.decisions || []).join("; ") || "-"],
                [t("problemsLabel"), ((clip.probe as any)?.problems || []).join("; ") || t("noneWord")],
                [t("tracksLabel"), clip.n_tracks],
              ]}
            />
          </Details>
        }
      />
      {!ready ? (
        <Card title={t("preparingVideoTitle")}>
          {clip.error ? <ErrorBox error={`${(clip.error as any).code}: ${(clip.error as any).message}`} /> : <p className="text-sm text-muted">{t("waitingForIngest")}</p>}
        </Card>
      ) : (
        <>
          <Section title={t("roiSectionTitle")} description={t("roiSectionDesc")}>
            <AtmPanel clip={clip} atm={atm} pts={pts} />
            <div className="flex items-center gap-3 text-xs">
              <span className="font-mono text-muted">{t("frameAt", { time: fmtTime(pts) })}</span>
              <input type="range" aria-label={t("framePositionAria")} min={0} max={Math.max(0.1, dur - 0.05)} step={0.1} value={pts} onChange={(e) => setPts(Number(e.target.value))} className="flex-1" />
            </div>
          </Section>
          <Section title={t("timeMapSectionTitle")} description={t("timeMapSectionDesc")}>
            <TimeMapPanel clip={clip} tz={atm?.tz || "UTC"} />
          </Section>
        </>
      )}
      {clip.kind === "transaction" && (
        <Section id="transactions" title={t("txnsSectionTitle")} description={t("txnsSectionDesc")}>
          <Card>
            {can("investigator") && <TransactionForm clip={clip} />}
            {!!txns.data?.length && (
              <ul className={cn("divide-y divide-line", can("investigator") && "mt-5 border-t border-line")}>
                {txns.data.map((tItem) => (
                  <li key={tItem.id} className="py-3 last:pb-0">
                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm">
                      <Link className={`${link} font-medium`} to={`/transactions/${tItem.id}`}>
                        {tItem.txn_ref || `#${tItem.id}`}
                      </Link>
                      <span className="font-mono text-xs">{tItem.txn_time_journal.replace("T", " ")}</span>
                      <StatusChip status={tItem.status} />
                    </div>
                    {!!(tItem.notes as string[]).length && <div className="mt-1 text-xs text-warn">{(tItem.notes as string[]).join("; ")}</div>}
                    <Details>
                      <KV
                        items={[
                          [t("videoTimeLabel"), fmtTime(tItem.t_txn_pts)],
                          [t("windowLabel"), `−${tItem.window_before_s} / +${tItem.window_after_s} s`],
                        ]}
                      />
                    </Details>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </Section>
      )}
      {(!!peopleQ.data?.length || !!episodesQ.data?.length) && (
        <Section id="people" title={t("clipPeopleTitle", { n: peopleQ.data?.length ?? 0 })} description={t("clipPeopleDesc")}>
          {!!peopleQ.data?.length && (
            <Card
              title={t("clipPeopleTitle", { n: peopleQ.data.length })}
              actions={
                can("investigator") && (
                  <Button size="sm" variant="outline" disabled={redescribe.isPending} onClick={() => redescribe.mutate()}>
                    {t("redescribeBtn")}
                  </Button>
                )
              }
            >
              {redescribe.isSuccess && <div className="mb-3 text-xs text-ok">{t("redescribeQueued")}</div>}
              {redescribe.error && <ErrorBox error={fmtErr(redescribe.error)} />}
              <div className="grid gap-3 md:grid-cols-2">
                {peopleQ.data.map((p) => (
                  <div key={p.track_id} className="space-y-2 rounded-control border border-line bg-bg p-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <Link to={`/tracks/${p.track_id}/faces`} className={`${link} text-sm font-semibold`}>
                          {t("personLower")} #{p.track_no}
                        </Link>
                        <StatusChip status={p.status} />
                        <RiskBadge level={p.risk_level} score={p.risk_score} />
                      </div>
                      <span className="font-mono text-xs text-muted">{fmtTime(p.t_start)}–{fmtTime(p.t_end)}</span>
                    </div>
                    {p.summary && <p className="text-xs text-fg">{p.summary}</p>}
                    <AttrChips attrs={p.attrs} flags={p.flags} />
                    <KeyframeStrip keyframes={p.keyframes || []} sizeClass="h-20 w-14" />
                  </div>
                ))}
              </div>
            </Card>
          )}
          {!!episodesQ.data?.length && (
            <Card
              title={t("clipEpisodesTitle", { n: episodesQ.data.length })}
              description={t("clipEpisodesDesc")}
              actions={
                <Link to={`/cases/${clip.case_id}/alerts`} className={buttonClass("outline", "sm")}>
                  {t("alertsBtn")}
                </Link>
              }
            >
              <div className="space-y-3">
                {episodesQ.data.map((ep) => (
                  <div key={ep.id} className="space-y-2 rounded-control border border-line bg-bg p-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <RiskBadge level={ep.risk_level} score={ep.risk_score} />
                      <span className="font-mono text-xs text-muted">
                        W{ep.idx} · {fmtTime(ep.t_start)}–{fmtTime(ep.t_end)}
                      </span>
                      {(ep.categories || []).map((c) => (
                        <Badge key={c} tone="amber">
                          {c.replaceAll("_", " ")}
                        </Badge>
                      ))}
                    </div>
                    {ep.reasoning && <p className="text-xs text-fg">{ep.reasoning}</p>}
                    {!!(ep.snapshots || []).length && (
                      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                        {(ep.snapshots as any[]).slice(0, 4).map((s, i) => (
                          <AuthImg key={i} path={s.url} className="aspect-video w-full rounded-control border border-line object-cover bg-black" />
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </Card>
          )}
        </Section>
      )}
      <JobToasts caseId={clip.case_id} />
    </CaseFrame>
  );
}
