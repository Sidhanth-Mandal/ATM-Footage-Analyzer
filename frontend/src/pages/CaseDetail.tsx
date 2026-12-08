import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { fmtErr, get, post, upload } from "../api/client";
import type { CaseOut, ClipOut, EpisodeOut, ExportOut, JobOut, SearchOut, TxnOut } from "../api/types";
import { useAuth } from "../auth";
import { RiskBadge } from "../components/appearance";
import { fmtBytes, StatusChip } from "../components/face";
import { JobToasts } from "../components/jobs";
import { Badge, Button, buttonClass, Card, Details, Empty, ErrorBox, KV, link, Mono, PageHeader, Progress, Section, Spinner } from "../components/ui";
import { CaseFrame, useCaseProgress, type CaseProgress, type Hint, type StepId } from "../components/workflow";
import { useI18n, type TranslationKey } from "../i18n";

interface UploadItem {
  name: string;
  progress: number;
  error?: string;
  done?: boolean;
}

function ClipUploader({ caseId }: { caseId: string }) {
  const { t } = useI18n();
  const [items, setItems] = useState<UploadItem[]>([]);
  const kind = "transaction";
  const [drag, setDrag] = useState(false);
  const qc = useQueryClient();

  const send = useCallback(
    async (files: FileList | File[]) => {
      const list = Array.from(files);
      setItems((x) => [...list.map((f) => ({ name: f.name, progress: 0 })), ...x]);
      for (const f of list) {
        const fd = new FormData();
        fd.append("file", f);
        fd.append("kind", kind);
        const set = (p: Partial<UploadItem>) => setItems((x) => x.map((i) => (i.name === f.name && !i.done && !i.error ? { ...i, ...p } : i)));
        try {
          await upload<ClipOut>(`/cases/${caseId}/clips`, fd, (p) => set({ progress: p }));
          set({ progress: 1, done: true });
          qc.invalidateQueries({ queryKey: ["clips", caseId] });
          qc.invalidateQueries({ queryKey: ["jobs", caseId] });
        } catch (e) {
          set({ error: fmtErr(e) });
        }
      }
    },
    [caseId, kind, qc],
  );

  return (
    <Card title={t("uploadFootageTitle")}>
      <label
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          send(e.dataTransfer.files);
        }}
        className={`flex cursor-pointer flex-col items-center justify-center gap-1 rounded-card border border-dashed px-4 py-8 text-sm transition-colors focus-within:ring-2 focus-within:ring-accent ${drag ? "border-accent bg-accent/10" : "border-line hover:bg-raised/40"}`}
      >
        <span className="font-medium text-fg">{t("dropFilesPrompt")}</span>
        <span className="text-xs text-muted">{t("dropFilesHint")}</span>
        <input type="file" multiple className="sr-only" onChange={(e) => e.target.files && send(e.target.files)} />
      </label>
      {!!items.length && (
        <ul className="mt-4 space-y-2 text-xs">
          {items.map((i, n) => (
            <li key={n} className="flex items-center gap-3">
              <span className="w-56 truncate">{i.name}</span>
              {i.error ? <span className="text-err">{i.error}</span> : <Progress value={i.progress} className="flex-1" />}
              {i.done && <Badge tone="green">{t("uploadedBadge")}</Badge>}
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

function ErrorPanel({ error }: { error: any }) {
  return (
    <div className="mt-2 rounded-control border border-err/40 bg-err/10 p-3 text-xs text-err">
      <div>
        <b>{error.code}</b>: {error.message}
        {error.vendor && <> (vendor: {error.vendor})</>}
      </div>
      {!!error.instructions?.length && (
        <ol className="mt-1 list-decimal pl-4">
          {error.instructions.map((s: string, i: number) => (
            <li key={i}>{s}</li>
          ))}
        </ol>
      )}
    </div>
  );
}

function ClipList({ caseId, clips }: { caseId: string; clips: ClipOut[] }) {
  const { can } = useAuth();
  const { t } = useI18n();
  const qc = useQueryClient();
  const reindex = useMutation({
    mutationFn: (ids: string[]) => post<JobOut[]>(`/cases/${caseId}/gallery/index`, { clip_ids: ids }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs", caseId] }),
  });
  if (!clips.length) return <Empty>{t("noClipsYet")}</Empty>;
  return (
    <ul className="divide-y divide-line">
      {clips.map((c) => {
        const p: any = c.probe || {};
        const tm: any = c.timemap;
        return (
          <li key={c.id} className="py-3 first:pt-0 last:pb-0">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
              <div className="min-w-0 flex-1">
                <div className="truncate font-medium">{c.orig_name}</div>
                <div className="text-xs text-muted">{c.kind === "transaction" ? t("transactionClip") : t("galleryClip")}</div>
              </div>
              <StatusChip status={c.status} />
              {tm ? <Badge tone="green">{t("timeSet")}</Badge> : <Badge tone="amber">{t("timeNotSet")}</Badge>}
              <div className="flex items-center gap-1">
                <Link to={`/clips/${c.id}/setup`} className={buttonClass("outline", "sm")}>
                  {c.kind === "transaction" ? t("setUpBtn") : t("open")}
                </Link>
                {can("investigator") && ["tracked", "indexed"].includes(c.status) && (
                  <Button size="sm" variant="ghost" onClick={() => reindex.mutate([c.id])} title={t("indexForSearchTitle")}>
                    {t("indexForSearchBtn")}
                  </Button>
                )}
              </div>
            </div>
            {c.error && <ErrorPanel error={c.error} />}
            <Details className="mt-1.5">
              <KV
                items={[
                  [t("sha256Label"), <Mono>{c.orig_sha256}</Mono>],
                  [t("sizeLabel"), fmtBytes(c.size)],
                  [t("videoLabel"), p.video_codec ? `${p.video_codec} ${p.width}×${p.height}` : "-"],
                  [t("frameRateLabel"), p.video_codec ? `${Number(p.avg_fps).toFixed(2)} fps · ${Number(p.duration_s).toFixed(1)} s${p.is_vfr ? " · VFR" : ""}${p.is_interlaced ? " · interlaced" : ""}` : "-"],
                  [t("normalisedLabel"), c.normalised ? ((c.ingest as any)?.decisions || []).join("; ") || t("yesWord") : t("noWord")],
                  [t("timeMapLabel"), tm ? `${tm.method} · ${c.start_wall?.replace("T", " ") || "-"}` : t("notSetWord")],
                  [t("clockOffsetLabel"), `${c.clock_offset_s > 0 ? "+" : ""}${c.clock_offset_s} s`],
                  [t("peopleTrackedLabel"), c.n_tracks],
                ]}
              />
            </Details>
          </li>
        );
      })}
    </ul>
  );
}

function caseHint(caseId: string, p: CaseProgress | undefined, canUpload: boolean, t: (k: TranslationKey) => string): Hint | undefined {
  if (!p) return undefined;
  const fi = p.firstIncomplete;
  const step = (id: StepId) => p.steps[id - 1];
  if (fi === null) return { text: t("hintAllDone"), action: { label: t("hintExportBtn"), to: `/cases/${caseId}/export` } };
  if (fi === 1)
    return {
      text: t("stepHint1"),
      action: canUpload ? { label: t("hintUploadFootage"), onClick: () => document.getElementById("footage")?.scrollIntoView({ behavior: "smooth" }) } : undefined,
    };
  if (fi === 2) {
    const clip = p.latest.txnClip;
    if (clip?.kind !== "transaction") return { text: t("hintGalleryOnly") };
    if (!clip.analysis_sha256 && !clip.error) return { text: t("hintVideoPreparing"), action: { label: t("hintSetUpClip"), to: step(2).to } };
    return { text: t("stepHint2"), action: { label: t("hintSetUpClip"), to: step(2).to } };
  }
  return {
    text: t(`stepHint${fi}` as TranslationKey),
    action: step(fi).to ? { label: t(`step${fi}` as TranslationKey), to: step(fi).to } : undefined,
  };
}

export default function CaseDetail() {
  const { id = "" } = useParams();
  const { t } = useI18n();
  const caseQ = useQuery({ queryKey: ["case", id], queryFn: () => get<CaseOut>(`/cases/${id}`) });
  const clips = useQuery({ queryKey: ["clips", id], queryFn: () => get<ClipOut[]>(`/cases/${id}/clips`), refetchInterval: 3000 });
  const txns = useQuery({ queryKey: ["txns", id], queryFn: () => get<TxnOut[]>(`/cases/${id}/transactions`), refetchInterval: 3000 });
  const searches = useQuery({ queryKey: ["searches", id], queryFn: () => get<SearchOut[]>(`/cases/${id}/searches`) });
  const exports = useQuery({ queryKey: ["exports", id], queryFn: () => get<ExportOut[]>(`/cases/${id}/exports`) });
  const alerts = useQuery({ queryKey: ["case-alerts", id, 38, false], queryFn: () => get<EpisodeOut[]>(`/cases/${id}/alerts?min_score=38&include_dismissed=false`) });
  const { progress } = useCaseProgress(id);
  const { can } = useAuth();

  if (caseQ.isLoading) return <Spinner />;
  if (caseQ.error) return <ErrorBox error={caseQ.error} />;
  const c = caseQ.data!;
  const fi = progress?.firstIncomplete;
  const current = fi && fi <= 3 ? fi : undefined;
  return (
    <CaseFrame caseId={id} current={current} progress={progress} hint={caseHint(id, progress, can("investigator"), t)}>
      <PageHeader
        title={<span className="font-mono">{c.ref_no}</span>}
        description={c.title}
        actions={
          <>
            <Link to={`/people?case_id=${id}`} className={buttonClass("outline", "sm")}>
              {t("navPeopleSearch")}
            </Link>
            <Link to={`/cases/${id}/alerts`} className={buttonClass(alerts.data?.length ? "primary" : "outline", "sm")}>
              {t("alertsBtn")}
              {!!alerts.data?.length && <Badge tone="red">{alerts.data.length}</Badge>}
            </Link>
          </>
        }
      />
      {!!alerts.data?.length && (
        <Section title={t("alertsSectionTitle")} description={t("alertsSectionDesc")}>
          <Card
            actions={
              <Link to={`/cases/${id}/alerts`} className={buttonClass("outline", "sm")}>
                {t("alertsBtn")} ({alerts.data.length})
              </Link>
            }
          >
            <ul className="divide-y divide-line">
              {alerts.data.slice(0, 4).map((a) => (
                <li key={a.id} className="flex flex-wrap items-center gap-3 py-2.5 first:pt-0 last:pb-0 text-sm">
                  <RiskBadge level={a.risk_level} score={a.risk_score} />
                  <Link to={`/cases/${id}/alerts`} className={`${link} font-medium`}>
                    {a.clip_name}
                  </Link>
                  <span className="text-xs text-muted line-clamp-1 flex-1">{a.reasoning}</span>
                  {(a.categories || []).map((cat) => (
                    <Badge key={cat} tone="amber">
                      {cat.replaceAll("_", " ")}
                    </Badge>
                  ))}
                </li>
              ))}
            </ul>
          </Card>
        </Section>
      )}
      <Section id="footage" title={t("footageSectionTitle")} description={t("footageSectionDesc")}>
        {can("investigator") && <ClipUploader caseId={id} />}
        <Card title={t("clipsCardTitle")}>{clips.data ? <ClipList caseId={id} clips={clips.data} /> : <Spinner />}</Card>
      </Section>
      <Section title={t("transactionsSectionTitle")} description={t("transactionsSectionDesc")}>
        <Card>
          {!txns.data?.length ? (
            <Empty>{t("noTxnsYet")}</Empty>
          ) : (
            <ul className="divide-y divide-line">
              {txns.data.map((tItem) => (
                <li key={tItem.id} className="flex flex-wrap items-center gap-x-4 gap-y-1 py-3 first:pt-0 last:pb-0">
                  <div className="min-w-0 flex-1">
                    <Link className={`${link} font-medium`} to={`/transactions/${tItem.id}`}>
                      {tItem.txn_ref || `#${tItem.id}`}
                    </Link>
                    <div className="truncate text-xs text-muted">{tItem.clip_name}</div>
                  </div>
                  <span className="font-mono text-xs">{tItem.txn_time_journal.replace("T", " ")}</span>
                  <span className="w-20 text-right font-mono text-xs">{tItem.amount != null ? tItem.amount.toLocaleString() : ""}</span>
                  <StatusChip status={tItem.status} />
                </li>
              ))}
            </ul>
          )}
        </Card>
      </Section>
      <Section title={t("resultsSectionTitle")} description={t("resultsSectionDesc")}>
        <Card>
          <div className="space-y-3 text-sm">
            {(searches.data || []).map((s) => (
              <div key={s.search_id} className="flex flex-wrap items-baseline gap-x-3">
                <Link className={link} to={`/search/${s.search_id}`}>
                  {t("searchNum", { id: s.search_id })}
                </Link>
                <span className="text-xs text-muted">
                  {t("possibleMatchesCount", { n: s.hits.length })} · {t("confirmedCount", { n: s.hits.filter((h) => h.review === "confirmed").length })} · {new Date(s.created_at).toLocaleString()}
                </span>
              </div>
            ))}
            {(exports.data || []).map((e) => (
              <div key={e.id}>
                <div className="flex flex-wrap items-center gap-3">
                  <span>{t("exportNum", { id: e.id })}</span>
                  <StatusChip status={e.status} />
                </div>
                {e.sha256 && (
                  <Details>
                    <KV items={[[t("sha256Label"), <Mono>{e.sha256}</Mono>]]} />
                  </Details>
                )}
              </div>
            ))}
            {!searches.data?.length && !exports.data?.length && <Empty>{t("nothingYet")}</Empty>}
          </div>
        </Card>
      </Section>
      <JobToasts caseId={id} />
    </CaseFrame>
  );
}
