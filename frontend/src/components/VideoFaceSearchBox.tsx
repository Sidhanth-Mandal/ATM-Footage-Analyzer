import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useState } from "react";
import { useNavigate } from "react-router-dom";
import { fmtErr, get, upload } from "../api/client";
import type { CaseOut, VideoFaceSearchOut } from "../api/types";
import { useAuth } from "../auth";
import { useI18n } from "../i18n";
import { ErrorBox, Label, Progress, Select } from "./ui";

export function VideoFaceSearchBox({
  onStarted,
  compact = false,
}: {
  onStarted?: (res: VideoFaceSearchOut) => void;
  compact?: boolean;
}) {
  const { can } = useAuth();
  const { t } = useI18n();
  const nav = useNavigate();
  const qc = useQueryClient();
  const [caseId, setCaseId] = useState("");
  const [drag, setDrag] = useState(false);
  const [prog, setProg] = useState<number | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const casesQ = useQuery({ queryKey: ["cases"], queryFn: () => get<CaseOut[]>("/cases") });

  const send = useCallback(
    async (files: FileList | File[]) => {
      const f = Array.from(files)[0];
      if (!f) return;
      setErr(null);
      setFileName(f.name);
      setProg(0);
      const fd = new FormData();
      fd.append("file", f);
      if (caseId) fd.append("case_id", caseId);
      try {
        const res = await upload<VideoFaceSearchOut>("/face-search/video", fd, (p) => setProg(p));
        setProg(null);
        setFileName(null);
        qc.invalidateQueries({ queryKey: ["video-face-searches"] });
        if (onStarted) onStarted(res);
        else nav(`/face-search/${res.id}`);
      } catch (e) {
        setProg(null);
        setErr(fmtErr(e));
      }
    },
    [caseId, nav, onStarted, qc],
  );

  if (!can("investigator")) return null;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end gap-3">
        <div className="min-w-[220px] flex-1">
          <label
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDrag(false);
              if (e.dataTransfer.files?.length) send(e.dataTransfer.files);
            }}
            className={`flex cursor-pointer flex-col items-center justify-center gap-1 rounded-card border border-dashed px-4 text-center text-sm transition-colors focus-within:ring-2 focus-within:ring-accent ${
              compact ? "py-5" : "py-8"
            } ${drag ? "border-accent bg-accent/10" : "border-line hover:bg-raised/40"}`}
          >
            <span className="font-medium text-fg">{t("faceSearchUploadPrompt")}</span>
            <span className="text-xs text-muted">{t("faceSearchUploadHint")}</span>
            <input
              type="file"
              accept="video/*,.mp4,.avi,.mov,.mkv,.wmv,.flv,.mpg,.264,.265,.dav"
              className="sr-only"
              onChange={(e) => {
                if (e.target.files?.length) send(e.target.files);
                e.target.value = "";
              }}
            />
          </label>
        </div>
        <div className="w-60">
          <Label>{t("caseFilterLabel")}</Label>
          <Select value={caseId} onChange={(e) => setCaseId(e.target.value)} className="w-full">
            <option value="">{t("allCasesOption")}</option>
            {(casesQ.data || []).map((c) => (
              <option key={c.id} value={c.id}>
                {c.ref_no} · {c.title}
              </option>
            ))}
          </Select>
        </div>
      </div>
      {prog !== null && (
        <div className="flex items-center gap-3 text-xs">
          <span className="max-w-xs truncate text-muted">{fileName}</span>
          <Progress value={prog} className="flex-1" />
          <span className="font-mono text-muted">{Math.round(prog * 100)}%</span>
        </div>
      )}
      {err && <ErrorBox error={err} />}
    </div>
  );
}
