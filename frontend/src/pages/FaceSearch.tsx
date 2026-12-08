import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { get, mediaUrl } from "../api/client";
import type { VideoFaceMatchTrackOut, VideoFaceSearchOut, VideoQueryTrackOut } from "../api/types";
import { AuthImg, FlagChips, fmtBytes, fmtTime, GradeBadge, StatusChip } from "../components/face";
import {
  Badge,
  Button,
  buttonClass,
  Card,
  Details,
  Dialog,
  Empty,
  ErrorBox,
  KV,
  link,
  PageHeader,
  Progress,
  Select,
  Spinner,
} from "../components/ui";
import { VideoFaceSearchBox } from "../components/VideoFaceSearchBox";
import { useI18n, type TranslationKey } from "../i18n";

function PlayMatchDialog({
  hit,
  onClose,
}: {
  hit: VideoFaceMatchTrackOut | null;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const f = hit?.faces?.[0];
  return (
    <Dialog
      open={!!hit}
      onClose={onClose}
      title={hit ? `${hit.clip_name} · ${t("personLower")} #${hit.track_no}` : ""}
      wide
    >
      {hit && (
        <video
          src={mediaUrl(`/media/proxy/${hit.clip_id}`)}
          controls
          autoPlay
          className="w-full rounded-control bg-black"
          onLoadedMetadata={(e) => {
            if (f) (e.target as HTMLVideoElement).currentTime = Math.max(0, f.pts - 1);
          }}
        />
      )}
    </Dialog>
  );
}

function bandBadgeTone(band: string): "green" | "accent" | "amber" | "neutral" {
  if (band === "strong") return "green";
  if (band === "possible") return "accent";
  if (band === "weak") return "amber";
  return "neutral";
}

function bandText(band: string, t: (k: TranslationKey) => string): string {
  if (band === "strong") return t("strongLabel");
  if (band === "possible") return t("possibleLabel");
  if (band === "weak") return t("weakLabel");
  return t("faceSearchLowLabel");
}

function MatchCard({
  hit,
  onPlay,
}: {
  hit: VideoFaceMatchTrackOut;
  onPlay: () => void;
}) {
  const { t } = useI18n();
  const lead = hit.faces?.[0];
  return (
    <div className="rounded-control border border-line bg-bg/40 p-3.5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={bandBadgeTone(hit.band)} className="font-mono">
              {(hit.score * 100).toFixed(1)}% ({hit.score.toFixed(3)}) · {bandText(hit.band, t)}
            </Badge>
            <span className="text-sm font-semibold text-fg">
              {hit.clip_name} · {t("personLower")} #{hit.track_no}
            </span>
            {hit.case_ref && <Badge tone="neutral">{hit.case_ref}</Badge>}
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-xs text-muted">
            {hit.template_sim != null && <span>{t("templateSimLabel")}: {hit.template_sim.toFixed(3)}</span>}
            {hit.top3_mean != null && <span>{t("top3FacesLabel")}: {hit.top3_mean.toFixed(3)}</span>}
            {lead?.wall_time && <span>{lead.wall_time.replace("T", " ").slice(0, 19)}</span>}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <Button size="sm" variant="ghost" onClick={onPlay}>
            {t("playAtMoment")}
          </Button>
          <Link to={`/tracks/${hit.track_id}/faces`} className={buttonClass("outline", "sm")}>
            {t("viewTrackBtn")}
          </Link>
          <Link to={`/clips/${hit.clip_id}/setup`} className={buttonClass("ghost", "sm")}>
            {t("openClipBtn")}
          </Link>
        </div>
      </div>

      {!!hit.faces?.length && (
        <div className="mt-3">
          <div className="mb-1.5 font-mono text-[11px] uppercase tracking-wide text-muted">
            {t("faceSearchTopFacesLabel")}
          </div>
          <div className="flex flex-wrap gap-3">
            {hit.faces.map((f) => (
              <div
                key={f.face_id}
                className="flex items-center gap-2.5 rounded-control border border-line bg-surface p-2"
              >
                <AuthImg
                  path={f.crop_url}
                  className="h-20 w-16 shrink-0 rounded-control border border-line object-cover bg-black"
                />
                <div className="space-y-1 text-xs">
                  <div className="flex items-center gap-1.5">
                    {f.score != null && (
                      <Badge tone="accent" className="font-mono">
                        {t("faceSearchFaceSim", { sim: `${(f.score * 100).toFixed(1)}%` })}
                      </Badge>
                    )}
                    <GradeBadge grade={f.grade} total={f.total} />
                  </div>
                  <div className="font-mono text-[11px] text-muted">
                    #{f.face_id} · {fmtTime(f.pts)}
                  </div>
                  <FlagChips flags={f.flags} />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function QueryTrackSection({
  track,
  minSim,
  onPlay,
}: {
  track: VideoQueryTrackOut;
  minSim: number;
  onPlay: (hit: VideoFaceMatchTrackOut) => void;
}) {
  const { t } = useI18n();
  const filtered = track.matches.filter((m) => m.score >= minSim);
  return (
    <Card
      title={t("faceSearchPersonSpan", {
        no: track.track_no,
        source: track.source,
        start: fmtTime(track.t_start),
        end: fmtTime(track.t_end),
      })}
      description={
        track.skipped_reason
          ? track.skipped_reason
          : `${t("facesScoredLabel")}: ${track.faces_scored} · ${t("searchableBadge")}: ${track.searchable_count}`
      }
      actions={
        <Badge tone={filtered.length ? "green" : "neutral"}>
          {t("faceSearchMatchesTitle", { n: filtered.length })}
        </Badge>
      }
    >
      <div className="space-y-5">
        <div>
          <div className="mb-2 font-mono text-[11px] uppercase tracking-wide text-muted">
            {t("faceSearchBestFaces")}
          </div>
          {!track.best_faces.length ? (
            <div className="text-xs text-muted">{t("faceSearchNoFacesExtracted")}</div>
          ) : (
            <div className="flex flex-wrap gap-3">
              {track.best_faces.map((f) => (
                <div
                  key={f.key}
                  className="w-28 space-y-1.5 rounded-control border border-line bg-bg/40 p-2 text-center"
                >
                  <AuthImg
                    path={f.crop_url}
                    className="mx-auto h-24 w-20 rounded-control border border-line object-cover bg-black"
                  />
                  <div className="flex items-center justify-center gap-1">
                    <GradeBadge grade={f.grade} total={f.total} />
                  </div>
                  <div className="font-mono text-[10px] text-muted">{fmtTime(f.pts)}</div>
                  {!f.searchable && <Badge tone="red">{t("notSearchableBadge")}</Badge>}
                </div>
              ))}
            </div>
          )}
        </div>

        <div>
          <div className="mb-2 font-mono text-[11px] uppercase tracking-wide text-muted">
            {t("faceSearchMatchesTitle", { n: filtered.length })}
          </div>
          {!filtered.length ? (
            <Empty>{t("faceSearchNoMatches")}</Empty>
          ) : (
            <div className="space-y-2.5">
              {filtered.map((m) => (
                <MatchCard key={`${track.track_no}-${m.track_id}`} hit={m} onPlay={() => onPlay(m)} />
              ))}
            </div>
          )}
        </div>
      </div>
    </Card>
  );
}

export default function FaceSearchPage() {
  const { id } = useParams();
  const nav = useNavigate();
  const { t } = useI18n();
  const [minSim, setMinSim] = useState(0.25);
  const [play, setPlay] = useState<VideoFaceMatchTrackOut | null>(null);

  const listQ = useQuery({
    queryKey: ["video-face-searches"],
    queryFn: () => get<VideoFaceSearchOut[]>("/face-search/video"),
    refetchInterval: 4000,
  });

  const recentList = Array.isArray(listQ.data) ? listQ.data : [];
  const activeId = id || recentList[0]?.id;

  const activeQ = useQuery({
    queryKey: ["video-face-search", activeId],
    queryFn: () => get<VideoFaceSearchOut>(`/face-search/video/${activeId}`),
    enabled: !!activeId,
    refetchInterval: (q) => {
      const st = q.state.data?.status;
      return st === "queued" || st === "running" ? 1500 : false;
    },
  });

  useEffect(() => {
    if (!id && recentList[0]?.id && recentList[0].status !== "done") {
      // keep polling active item
    }
  }, [id, recentList]);

  const active = activeQ.data && Array.isArray(activeQ.data.tracks) ? activeQ.data : undefined;
  const totalMatches = active
    ? active.tracks.reduce((acc, tr) => acc + tr.matches.filter((m) => m.score >= minSim).length, 0)
    : 0;

  return (
    <div className="space-y-6">
      <PageHeader title={t("faceSearchTitle")} description={t("faceSearchDesc")} />

      <Card title={t("uploadFootageTitle")}>
        <VideoFaceSearchBox onStarted={(res) => nav(`/face-search/${res.id}`)} />
      </Card>

      {activeQ.isLoading && activeId && <Spinner />}
      {activeQ.error && <ErrorBox error={activeQ.error} />}

      {active && (
        <div className="space-y-4">
          <Card
            title={
              <div className="flex flex-wrap items-center gap-2">
                <span>{active.orig_name}</span>
                <StatusChip status={active.status} />
                {active.elapsed_s != null && (
                  <Badge tone="neutral" className="font-mono">
                    {active.elapsed_s.toFixed(1)}s
                  </Badge>
                )}
              </div>
            }
            description={
              active.status === "done"
                ? t("faceSearchIndexStats", {
                    faces: active.index_faces,
                    templates: active.index_templates,
                  })
                : active.message || t("faceSearchExtracting")
            }
            actions={
              active.status === "done" ? (
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[11px] uppercase tracking-wide text-muted">
                    {t("faceSearchMinSimLabel")}
                  </span>
                  <Select
                    value={String(minSim)}
                    onChange={(e) => setMinSim(Number(e.target.value))}
                    className="h-8 text-xs"
                  >
                    <option value="0.15">≥ 15% (0.15)</option>
                    <option value="0.25">≥ 25% (0.25 · Weak+)</option>
                    <option value="0.35">≥ 35% (0.35 · Possible+)</option>
                    <option value="0.45">≥ 45% (0.45 · Strong)</option>
                  </Select>
                </div>
              ) : undefined
            }
          >
            {(active.status === "queued" || active.status === "running") && (
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs text-muted">
                  <span className="flex items-center gap-2">
                    <Spinner /> {active.message || t("faceSearchExtracting")}
                  </span>
                  <span className="font-mono">{Math.round((active.progress || 0) * 100)}%</span>
                </div>
                <Progress value={active.progress || 0} />
              </div>
            )}

            {active.status === "failed" && <ErrorBox error={active.error || t("jobFailed")} />}

            {active.status === "done" && (
              <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-muted">
                <span>
                  {t("peopleTrackedLabel")}: <b className="text-fg">{active.tracks.length}</b> ·{" "}
                  {t("faceSearchMatchesTitle", { n: totalMatches })} · {fmtBytes(active.size)}
                </span>
                <Details label={t("bandThresholdsLabel")}>
                  <KV
                    items={[
                      [t("strongLabel"), `≥ ${Number(active.bands.strong ?? 0.45).toFixed(2)}`],
                      [t("possibleLabel"), `≥ ${Number(active.bands.possible ?? 0.35).toFixed(2)}`],
                      [t("weakLabel"), `≥ ${Number(active.bands.weak ?? 0.25).toFixed(2)}`],
                    ]}
                  />
                </Details>
              </div>
            )}
          </Card>

          {active.status === "done" && !active.tracks.length && (
            <Empty>{t("noFaceDetected")}</Empty>
          )}

          {active.status === "done" &&
            active.tracks.map((tr) => (
              <QueryTrackSection key={tr.track_no} track={tr} minSim={minSim} onPlay={setPlay} />
            ))}
        </div>
      )}

      <Card title={t("faceSearchRecentTitle")}>
        {listQ.isLoading && <Spinner />}
        {listQ.data && !recentList.length && <Empty>{t("faceSearchNoRecent")}</Empty>}
        {!!recentList.length && (
          <ul className="divide-y divide-line text-sm">
            {recentList.map((item) => {
              const mCount = item.tracks.reduce(
                (acc, tr) => acc + tr.matches.filter((m) => m.score >= minSim).length,
                0,
              );
              return (
                <li
                  key={item.id}
                  className="flex flex-wrap items-center justify-between gap-3 py-2.5 first:pt-0 last:pb-0"
                >
                  <div className="min-w-0 flex-1">
                    <Link
                      to={`/face-search/${item.id}`}
                      className={`${link} font-medium ${item.id === active?.id ? "underline" : ""}`}
                    >
                      {item.orig_name}
                    </Link>
                    <div className="text-xs text-muted">
                      {fmtBytes(item.size)} · {new Date(item.created_at).toLocaleString()}
                      {item.status === "done" && ` · ${item.tracks.length} tracks · ${mCount} matches`}
                    </div>
                  </div>
                  <StatusChip status={item.status} />
                </li>
              );
            })}
          </ul>
        )}
      </Card>

      <PlayMatchDialog hit={play} onClose={() => setPlay(null)} />
    </div>
  );
}
