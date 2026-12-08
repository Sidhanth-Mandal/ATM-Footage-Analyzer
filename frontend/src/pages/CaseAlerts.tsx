import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { fmtErr, get, post } from "../api/client";
import type { EpisodeOut } from "../api/types";
import { useAuth } from "../auth";
import { AttrChips, RiskBadge } from "../components/appearance";
import { AuthImg, fmtTime } from "../components/face";
import { Badge, Button, buttonClass, Card, Details, Dialog, Empty, ErrorBox, Input, KV, Label, PageHeader, Select, Spinner } from "../components/ui";
import { CaseFrame } from "../components/workflow";
import { useI18n } from "../i18n";

interface Snap {
  index?: number;
  pts?: number;
  wall_time?: string | null;
  url?: string;
}

function ReviewBox({ ep, caseId }: { ep: EpisodeOut; caseId: string }) {
  const { t } = useI18n();
  const { can } = useAuth();
  const qc = useQueryClient();
  const [note, setNote] = useState(ep.note || "");

  const review = useMutation({
    mutationFn: (decision: "confirmed" | "dismissed") =>
      post<EpisodeOut>(`/episodes/${ep.id}/review`, { decision, note: note.trim() || null }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["case-alerts", caseId] }),
  });

  const badge =
    ep.review === "confirmed" ? (
      <Badge tone="red">{t("alertConfirmedBadge")}</Badge>
    ) : ep.review === "dismissed" ? (
      <Badge tone="neutral">{t("alertDismissedBadge")}</Badge>
    ) : (
      <Badge tone="amber">{t("alertUnreviewedBadge")}</Badge>
    );

  if (!can("investigator")) {
    return (
      <div className="space-y-1">
        {badge}
        {ep.note && <p className="text-xs text-muted">{ep.note}</p>}
      </div>
    );
  }

  return (
    <div className="space-y-2">
      <div className="flex items-center gap-2">
        {badge}
        {ep.reviewed_at && <span className="font-mono text-[10px] text-muted">{new Date(ep.reviewed_at).toLocaleString()}</span>}
      </div>
      <Input
        value={note}
        onChange={(e) => setNote(e.target.value)}
        placeholder={t("alertNotePlaceholder")}
        aria-label={t("alertNotePlaceholder")}
        className="h-8 text-xs"
      />
      <div className="flex flex-wrap gap-1.5">
        <Button
          size="sm"
          variant={ep.review === "confirmed" ? "danger" : "outline"}
          disabled={review.isPending}
          onClick={() => review.mutate("confirmed")}
        >
          {t("confirmAlertBtn")}
        </Button>
        <Button
          size="sm"
          variant={ep.review === "dismissed" ? "secondary" : "ghost"}
          disabled={review.isPending}
          onClick={() => review.mutate("dismissed")}
        >
          {t("dismissAlertBtn")}
        </Button>
      </div>
      {review.error && <ErrorBox error={fmtErr(review.error)} />}
    </div>
  );
}

function AlertCard({ ep, caseId, onZoom }: { ep: EpisodeOut; caseId: string; onZoom: (s: Snap) => void }) {
  const { t } = useI18n();
  const snaps = ((ep.snapshots || []) as Snap[]).slice(0, 4);
  const telEntries = Object.entries(ep.telemetry || {}).filter(([, v]) => v != null && (!Array.isArray(v) || v.length > 0));
  return (
    <Card
      title={
        <div className="flex flex-wrap items-center gap-2">
          <RiskBadge level={ep.risk_level} score={ep.risk_score} />
          <span>{ep.clip_name}</span>
          <span className="font-mono text-xs text-muted">
            W{ep.idx} · {fmtTime(ep.t_start)}–{fmtTime(ep.t_end)}
            {ep.wall_start ? ` · ${ep.wall_start.replace("T", " ").slice(0, 19)}` : ""}
          </span>
        </div>
      }
      actions={
        <Link to={`/clips/${ep.clip_id}/setup#people`} className={buttonClass("ghost", "sm")}>
          {t("openClipBtn")}
        </Link>
      }
    >
      <div className="grid gap-5 lg:grid-cols-[1fr_260px]">
        <div className="space-y-4">
          <div className="flex flex-wrap gap-1.5">
            {(ep.categories || []).map((c) => (
              <Badge key={c} tone="amber">
                {c.replaceAll("_", " ")}
              </Badge>
            ))}
            {ep.transaction_behavior && (
              <Badge tone="slate">{ep.transaction_behavior.replaceAll("_", " ")}</Badge>
            )}
          </div>
          {ep.reasoning && <p className="text-sm text-fg">{ep.reasoning}</p>}

          {!!snaps.length && (
            <div>
              <div className="mb-1.5 font-mono text-[11px] uppercase tracking-wide text-muted">{t("sceneSnapshotsLabel")}</div>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {snaps.map((s, i) => (
                  <button
                    key={s.index ?? i}
                    type="button"
                    onClick={() => onZoom(s)}
                    className="group text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                  >
                    <AuthImg
                      path={s.url}
                      className="aspect-video w-full rounded-control border border-line object-cover bg-black transition-opacity group-hover:opacity-90"
                    />
                    <div className="mt-0.5 font-mono text-[10px] text-muted">{fmtTime(s.pts)}</div>
                  </button>
                ))}
              </div>
            </div>
          )}

          {!!ep.people?.length && (
            <div>
              <div className="mb-1.5 font-mono text-[11px] uppercase tracking-wide text-muted">{t("peopleInEpisodeLabel")}</div>
              <div className="grid gap-2 sm:grid-cols-2">
                {ep.people.map((p) => (
                  <div key={p.track_id} className="flex gap-3 rounded-control border border-line bg-bg p-2.5">
                    {p.keyframes?.[0] ? (
                      <AuthImg path={p.keyframes[0].url} className="h-20 w-16 shrink-0 rounded-control border border-line object-cover bg-black" />
                    ) : (
                      <div className="h-20 w-16 shrink-0 rounded-control bg-raised" />
                    )}
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <Link to={`/tracks/${p.track_id}/faces`} className="font-medium text-accent hover:underline">
                          {t("personLower")} #{p.track_no}
                        </Link>
                        <span className="font-mono text-[10px] text-muted">{fmtTime(p.t_start)}–{fmtTime(p.t_end)}</span>
                      </div>
                      {p.summary && <p className="line-clamp-2 text-xs text-fg">{p.summary}</p>}
                      <AttrChips attrs={p.attrs} flags={p.flags} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {(!!telEntries.length || !!(ep.tamper || []).length) && (
            <Details label={t("telemetryLabel")}>
              <KV
                items={[
                  ...telEntries.map(([k, v]): [string, string] => [
                    k.replaceAll("_", " "),
                    Array.isArray(v) ? v.join(", ") : String(v),
                  ]),
                  ...((ep.tamper || []).length
                    ? [[t("tamperLabel"), JSON.stringify(ep.tamper)] as [string, string]]
                    : []),
                ]}
              />
            </Details>
          )}
        </div>
        <div className="border-t border-line pt-4 lg:border-l lg:border-t-0 lg:pl-5 lg:pt-0">
          <ReviewBox ep={ep} caseId={caseId} />
        </div>
      </div>
    </Card>
  );
}

export default function CaseAlerts() {
  const { id = "" } = useParams();
  const { t } = useI18n();
  const [minScore, setMinScore] = useState(38);
  const [includeDismissed, setIncludeDismissed] = useState(false);
  const [zoom, setZoom] = useState<Snap | null>(null);

  const alertsQ = useQuery({
    queryKey: ["case-alerts", id, minScore, includeDismissed],
    queryFn: () => get<EpisodeOut[]>(`/cases/${id}/alerts?min_score=${minScore}&include_dismissed=${includeDismissed}`),
  });

  return (
    <CaseFrame caseId={id}>
      <PageHeader
        title={t("caseAlertsTitle")}
        description={t("caseAlertsDesc")}
        actions={
          <Link to={`/people?case_id=${id}`} className={buttonClass("outline", "sm")}>
            {t("navPeopleSearch")}
          </Link>
        }
      />
      <div className="flex flex-wrap items-center gap-4 rounded-card border border-line bg-surface px-5 py-3">
        <div className="flex items-center gap-2">
          <Label>{t("minScoreFilterLabel")}</Label>
          <Select value={String(minScore)} onChange={(e) => setMinScore(Number(e.target.value))}>
            <option value="80">{t("risk_critical")} (≥ 80)</option>
            <option value="60">{t("risk_high")} (≥ 60)</option>
            <option value="38">{t("risk_medium")} (≥ 38)</option>
            <option value="20">{t("risk_low")} (≥ 20)</option>
            <option value="0">All (≥ 0)</option>
          </Select>
        </div>
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" checked={includeDismissed} onChange={(e) => setIncludeDismissed(e.target.checked)} />
          {t("includeDismissedLabel")}
        </label>
      </div>

      {alertsQ.isLoading && <Spinner />}
      {alertsQ.error && <ErrorBox error={fmtErr(alertsQ.error)} />}
      {alertsQ.data && !alertsQ.data.length && <Empty>{t("noAlertsEmpty")}</Empty>}
      <div className="space-y-4">
        {(alertsQ.data || []).map((ep) => (
          <AlertCard key={ep.id} ep={ep} caseId={id} onZoom={setZoom} />
        ))}
      </div>

      <Dialog
        open={!!zoom}
        onClose={() => setZoom(null)}
        title={zoom ? `${fmtTime(zoom.pts)}${zoom.wall_time ? ` · ${zoom.wall_time.replace("T", " ").slice(0, 19)}` : ""}` : ""}
        wide
      >
        {zoom && <AuthImg path={zoom.url} className="max-h-[75vh] w-full rounded-control bg-black object-contain" />}
      </Dialog>
    </CaseFrame>
  );
}
