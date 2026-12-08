import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { get, post } from "../api/client";
import type { JobOut } from "../api/types";
import { useAuth } from "../auth";
import { useI18n } from "../i18n";
import { StatusChip } from "./face";
import { Button, Progress } from "./ui";

const ACTIVE = new Set(["queued", "running", "cancel_requested"]);

function jobTargetKey(j: JobOut): string {
  const p = (j.payload || {}) as Record<string, unknown>;
  const target = p.clip_id ?? p.transaction_id ?? p.export_id ?? p.reconstruction_id ?? "";
  return `${j.type}:${String(target)}`;
}

export function useCaseJobs(caseId?: string) {
  return useQuery({
    queryKey: ["jobs", caseId],
    queryFn: () => get<JobOut[]>(`/cases/${caseId}/jobs`),
    enabled: !!caseId,
    refetchInterval: (q) => ((q.state.data || []).some((j) => ACTIVE.has(j.status)) ? 1000 : 5000),
  });
}

/** Wait for one job to finish (1 s polling). */
export function useJob(id?: number | null) {
  return useQuery({
    queryKey: ["job", id],
    queryFn: () => get<JobOut>(`/jobs/${id}`),
    enabled: !!id,
    refetchInterval: (q) => (q.state.data && !ACTIVE.has(q.state.data.status) ? false : 1000),
  });
}

/** Floating list of active jobs for a case; invalidates case data whenever a job finishes. */
export function JobToasts({ caseId }: { caseId?: string }) {
  const { data } = useCaseJobs(caseId);
  const qc = useQueryClient();
  const { can } = useAuth();
  const { t } = useI18n();
  const seen = useRef<Record<number, string>>({});
  const [dismissed, setDismissed] = useState<Set<number>>(new Set());
  useEffect(() => {
    let changed = false;
    for (const j of data || []) {
      const prev = seen.current[j.id];
      if (prev && prev !== j.status && !ACTIVE.has(j.status)) changed = true;
      seen.current[j.id] = j.status;
    }
    if (changed) qc.invalidateQueries({ predicate: (q) => q.queryKey[0] !== "jobs" });
  }, [data, qc]);
  const list = data || [];
  const active = list.filter((j) => ACTIVE.has(j.status));
  // Hide a historical failure once a newer job for the same target succeeded or is running.
  const latestByTarget = new Map<string, number>();
  for (const j of list) {
    const k = jobTargetKey(j);
    const prev = latestByTarget.get(k);
    if (prev === undefined || j.id > prev) latestByTarget.set(k, j.id);
  }
  const failed = list
    .filter((j) => j.status === "failed" && !dismissed.has(j.id) && latestByTarget.get(jobTargetKey(j)) === j.id)
    .slice(0, 2);
  if (!active.length && !failed.length) return null;
  return (
    <div className="fixed bottom-4 right-4 z-30 w-80 space-y-2" aria-live="polite">
      {active.map((j) => (
        <div key={j.id} className="rounded-card border border-line bg-surface p-3 text-xs shadow-lg shadow-black/10">
          <div className="mb-2 flex items-center justify-between gap-2">
            <span className="font-semibold">
              {j.type} <span className="font-mono font-normal text-muted">#{j.id}</span>
            </span>
            <StatusChip status={j.status} />
          </div>
          <Progress value={j.progress} />
          <div className="mt-1.5 flex items-center justify-between gap-2 text-muted">
            <span className="truncate">{j.message || t("waitingForWorker")}</span>
            {can("investigator") && j.status !== "cancel_requested" && (
              <Button size="sm" variant="ghost" onClick={() => post(`/jobs/${j.id}/cancel`).then(() => qc.invalidateQueries({ queryKey: ["jobs"] }))}>
                {t("cancel")}
              </Button>
            )}
          </div>
        </div>
      ))}
      {failed.map((j) => (
        <div key={j.id} className="flex items-start justify-between gap-2 rounded-card border border-err/40 bg-surface p-3 text-xs text-err shadow-lg shadow-black/10">
          <div className="min-w-0 flex-1 break-words">
            <b>{j.type}</b> #{j.id} {t("jobFailed")}: {j.message}
          </div>
          <button
            type="button"
            aria-label={t("close")}
            onClick={() => setDismissed((s) => new Set(s).add(j.id))}
            className="shrink-0 rounded-control px-1.5 py-0.5 text-muted hover:bg-raised hover:text-fg"
          >
            ✕
          </button>
        </div>
      ))}
    </div>
  );
}
