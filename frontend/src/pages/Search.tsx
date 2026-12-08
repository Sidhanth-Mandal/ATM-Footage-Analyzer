import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useParams } from "react-router-dom";
import { fmtErr, get, mediaUrl, post } from "../api/client";
import type { FaceBrief, HitOut, SearchOut } from "../api/types";
import { useAuth } from "../auth";
import { AuthImg, FlagChips, fmtTime, GradeBadge } from "../components/face";
import { Badge, Button, Card, Details, Dialog, Empty, ErrorBox, Input, KV, PageHeader, Spinner } from "../components/ui";
import { CaseFrame, type Hint } from "../components/workflow";
import { useI18n, type TranslationKey } from "../i18n";

function QueryStrip({ faces }: { faces: FaceBrief[] }) {
  return (
    <div className="flex flex-wrap gap-3">
      {faces.map((f) => (
        <div key={f.id} className="space-y-1 text-center">
          <AuthImg path={f.crop_url} className="h-24 w-20 rounded-control border border-line object-cover" />
          <GradeBadge grade={f.grade} total={f.total} />
        </div>
      ))}
    </div>
  );
}

function ReviewButtons({ hit }: { hit: HitOut }) {
  const { t } = useI18n();
  const qc = useQueryClient();
  const { can } = useAuth();
  const [note, setNote] = useState(hit.note || "");
  const m = useMutation({
    mutationFn: (decision: string) => post<HitOut>(`/search_hits/${hit.id}/review`, { decision, note }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["search"] }),
  });
  if (!can("investigator"))
    return hit.review ? <Badge tone={hit.review === "confirmed" ? "green" : "neutral"}>{hit.review === "confirmed" ? t("confirmedWord") : t("rejectedWord")}</Badge> : <Badge tone="amber">{t("notReviewedWord")}</Badge>;
  return (
    <div className="space-y-2">
      <div>{hit.review ? <Badge tone={hit.review === "confirmed" ? "green" : "neutral"}>{hit.review === "confirmed" ? t("confirmedWord") : t("rejectedWord")}</Badge> : <Badge tone="amber">{t("notReviewedWord")}</Badge>}</div>
      <Input value={note} onChange={(e) => setNote(e.target.value)} placeholder={t("reviewNotePlaceholder")} aria-label={t("reviewNotePlaceholder")} className="h-8 text-xs" />
      <div className="flex gap-1">
        <Button size="sm" variant={hit.review === "confirmed" ? "primary" : "outline"} onClick={() => m.mutate("confirmed")}>
          {t("confirmMatchBtn")}
        </Button>
        <Button size="sm" variant={hit.review === "rejected" ? "secondary" : "ghost"} onClick={() => m.mutate("rejected")}>
          {t("rejectBtn")}
        </Button>
      </div>
      {m.error && <ErrorBox error={fmtErr(m.error)} />}
    </div>
  );
}

function PlayAt({ hit, onClose }: { hit: HitOut | null; onClose: () => void }) {
  const { t } = useI18n();
  const f = hit?.faces?.[0] as FaceBrief | undefined;
  return (
    <Dialog open={!!hit} onClose={onClose} title={hit ? `${hit.clip_name} ${t("atTime", { time: fmtTime(f?.pts) })}` : ""} wide>
      {hit && f && <video src={mediaUrl(`/media/proxy/${hit.clip_id}`)} controls autoPlay className="w-full rounded-control bg-black" onLoadedMetadata={(e) => ((e.target as HTMLVideoElement).currentTime = Math.max(0, f.pts - 1))} />}
    </Dialog>
  );
}

function HitCard({ hit, query, onPlay }: { hit: HitOut; query: FaceBrief[]; onPlay: () => void }) {
  const { t } = useI18n();
  const faces = hit.faces as FaceBrief[];
  const bandTone = hit.band === "strong" ? "accent" : "neutral";
  return (
    <div className="flex flex-wrap gap-4 rounded-control border border-line p-3">
      <div className="flex gap-1.5">
        <div className="text-center font-mono text-[10px] text-muted">
          <AuthImg path={query[0]?.crop_url} className="h-28 w-22 rounded-control border border-line object-cover" />
          {t("queryWord")}
        </div>
        {faces.map((f) => (
          <div key={f.id} className="text-center font-mono text-[10px] text-muted">
            <AuthImg path={f.crop_url} className="h-28 w-22 rounded-control border border-line object-cover" />
            {f.grade} {f.total.toFixed(0)}
          </div>
        ))}
      </div>
      <div className="min-w-0 flex-1 space-y-1.5 text-xs">
        <div className="flex items-center gap-2">
          <Badge tone={bandTone} className={hit.band === "weak" ? "opacity-70" : ""}>
            {t(`${hit.band}Label` as TranslationKey)}
          </Badge>
        </div>
        <div className="text-sm">
          {hit.clip_name} · {t("personLower")} {hit.track_no}
        </div>
        {faces[0] && <div className="font-mono text-muted">{t("atTime", { time: fmtTime(faces[0].pts) })}</div>}
        <Button size="sm" variant="ghost" onClick={onPlay}>
          {t("playAtMoment")}
        </Button>
        <Details>
          <KV
            items={[
              [t("scoreLabel"), hit.score.toFixed(3)],
              [t("templateSimLabel"), Number((hit.parts as any).template_sim ?? NaN).toFixed(3)],
              [t("top3FacesLabel"), Number((hit.parts as any).top3_mean ?? NaN).toFixed(3)],
              [t("wallTimeLabel"), faces[0]?.wall_time?.replace("T", " ").slice(0, 19) || "-"],
              [t("flagsLabel"), faces[0] ? <FlagChips flags={faces[0].flags} /> : "-"],
            ]}
          />
        </Details>
      </div>
      <div className="w-64">
        <ReviewButtons hit={hit} />
      </div>
    </div>
  );
}

function searchHint(s: SearchOut, t: (k: TranslationKey, v?: Record<string, string | number>) => string): Hint {
  const open = s.hits.filter((h) => !h.review && h.band !== "weak").length;
  if (open) return { text: t("searchHintOpen", { n: open }) };
  return { text: t("searchHintNext"), action: { label: t("exportConfirmedBtn"), to: `/cases/${s.case_id}/export` } };
}

export default function SearchPage() {
  const { id = "" } = useParams();
  const { t } = useI18n();
  const q = useQuery({ queryKey: ["search", id], queryFn: () => get<SearchOut>(`/search/${id}`) });
  const [play, setPlay] = useState<HitOut | null>(null);
  if (q.isLoading) return <Spinner />;
  if (q.error) return <ErrorBox error={q.error} />;
  const s = q.data!;
  const query = s.query_faces as unknown as FaceBrief[];
  const groups = ["strong", "possible", "weak"] as const;
  return (
    <CaseFrame caseId={s.case_id} current={6} hint={searchHint(s, t)}>
      <PageHeader
        title={t("searchResultsTitle")}
        description={t("searchResultsDesc")}
        meta={!s.calibrated && <span className="text-sm text-warn">{t("uncalibratedWarn")}</span>}
      />
      <Card title={t("searchedWithTitle")}>
        <QueryStrip faces={query} />
        <Details label={t("bandThresholdsLabel")} className="mt-3">
          <KV
            items={[
              [t("strongLabel"), `≥ ${s.bands.strong?.toFixed(3)}`],
              [t("possibleLabel"), `≥ ${s.bands.possible?.toFixed(3)}`],
              [t("weakLabel"), `≥ ${s.bands.weak?.toFixed(3)}`],
            ]}
          />
        </Details>
      </Card>
      {groups.map((g) => {
        const hits = s.hits.filter((h) => h.band === g);
        return (
          <Card key={g} title={`${t(`${g}Title` as TranslationKey)} (${hits.length})`} description={t(`${g}Text` as TranslationKey)}>
            {!hits.length ? <Empty>{t("noneDot")}</Empty> : <div className="space-y-2">{hits.map((h) => <HitCard key={h.id} hit={h} query={query} onPlay={() => setPlay(h)} />)}</div>}
          </Card>
        );
      })}
      <Card title={t("notComparableTitle", { n: s.not_comparable.length })} description={t("notComparableDesc")}>
        <Details label={t("peopleNotComparableLabel")}>
          <div className="flex flex-wrap gap-2">
            {(s.not_comparable as any[]).slice(0, 60).map((n) => (
              <div key={n.track_id} className="w-28 text-[10px] text-muted">
                {n.face ? <AuthImg path={n.face.crop_url} className="h-24 w-24 rounded-control border border-line object-cover" /> : <div className="h-24 w-24 rounded-control bg-raised" />}
                <div className="truncate text-fg">{n.clip_name}</div>
                <div>
                  {t("personLower")} {n.track_no}: {n.reason.replace("not comparable: ", "")}
                </div>
              </div>
            ))}
          </div>
        </Details>
      </Card>
      <PlayAt hit={play} onClose={() => setPlay(null)} />
    </CaseFrame>
  );
}
