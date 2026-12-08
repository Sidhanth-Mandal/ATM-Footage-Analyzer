import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Navigate } from "react-router-dom";
import { fmtErr, get, post } from "../api/client";
import type { PasswordResetRequestOut } from "../api/types";
import { useAuth } from "../auth";
import { Badge, Button, Card, cn, Empty, ErrorBox, Input, PageHeader, Spinner, th, tr } from "../components/ui";
import { useI18n } from "../i18n";

type Filter = "pending" | "all" | "approved" | "rejected";

function StatusBadge({ status }: { status: PasswordResetRequestOut["status"] }) {
  const { t } = useI18n();
  if (status === "approved") return <Badge tone="green">{t("approved")}</Badge>;
  if (status === "rejected") return <Badge tone="red">{t("rejected")}</Badge>;
  return <Badge tone="amber">{t("pending")}</Badge>;
}

export default function ResetRequests() {
  const { can } = useAuth();
  const { t, roleLabel } = useI18n();
  const qc = useQueryClient();
  const [filter, setFilter] = useState<Filter>("pending");
  const [notes, setNotes] = useState<Record<number, string>>({});
  const [err, setErr] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  if (!can("admin")) return <Navigate to="/cases" replace />;

  const q = useQuery({
    queryKey: ["admin-reset-requests", filter],
    queryFn: () =>
      get<PasswordResetRequestOut[]>(
        filter === "all" ? "/admin/password-reset-requests" : `/admin/password-reset-requests?status=${filter}`,
      ),
    refetchInterval: 10000,
  });

  const decide = useMutation({
    mutationFn: ({ id, action, note }: { id: number; action: "approve" | "reject"; note: string }) =>
      post<PasswordResetRequestOut>(`/admin/password-reset-requests/${id}/${action}`, { admin_note: note }),
    onSuccess: (res, vars) => {
      setErr(null);
      setNotice(
        vars.action === "approve"
          ? t("actionSuccessApproved", { username: res.username })
          : t("actionSuccessRejected", { username: res.username }),
      );
      qc.invalidateQueries({ queryKey: ["admin-reset-requests"] });
    },
    onError: (e) => {
      setNotice(null);
      setErr(fmtErr(e));
    },
  });

  const tabs: { id: Filter; label: string }[] = [
    { id: "pending", label: t("pending") },
    { id: "approved", label: t("approved") },
    { id: "rejected", label: t("rejected") },
    { id: "all", label: t("all") },
  ];

  return (
    <div className="space-y-6">
      <PageHeader title={t("requestsTitle")} description={t("requestsDesc")} />

      <Card
        title={t("requestsCardTitle")}
        actions={
          <div className="flex items-center gap-1 rounded-control border border-line bg-bg p-1 text-xs">
            {tabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilter(tab.id)}
                className={cn(
                  "rounded-[7px] px-2.5 py-1 font-medium transition-colors",
                  filter === tab.id ? "bg-accent text-white" : "text-muted hover:bg-raised hover:text-fg",
                )}
              >
                {tab.label}
              </button>
            ))}
          </div>
        }
      >
        {notice && (
          <div className="mb-4 rounded-control border border-ok/40 bg-ok/10 px-3 py-2 text-sm text-ok">
            {notice}
          </div>
        )}
        {err && <ErrorBox error={err} />}
        {q.isLoading ? (
          <Spinner />
        ) : q.error ? (
          <ErrorBox error={fmtErr(q.error)} />
        ) : !q.data?.length ? (
          <Empty>{t("noRequests")}</Empty>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr>
                  <th className={th}>{t("colHashNum")}</th>
                  <th className={th}>{t("colRequestedBy")}</th>
                  <th className={th}>{t("colReason")}</th>
                  <th className={th}>{t("colRequestedAt")}</th>
                  <th className={th}>{t("colStatus")}</th>
                  <th className={th}>{t("colAdminNote")}</th>
                  <th className={`${th} text-right`}>{t("colActions")}</th>
                </tr>
              </thead>
              <tbody>
                {q.data.map((r) => (
                  <tr key={r.id} className={`${tr} align-middle`}>
                    <td className="py-3 pr-3 font-mono text-xs text-muted">#{r.id}</td>
                    <td className="py-3 pr-3">
                      <div className="font-medium text-fg">{r.username}</div>
                      <div className="font-mono text-[11px] uppercase text-muted">{roleLabel(r.user_role)}</div>
                    </td>
                    <td className="max-w-xs py-3 pr-3 text-xs text-fg">
                      {r.reason || <span className="text-muted">—</span>}
                    </td>
                    <td className="whitespace-nowrap py-3 pr-3 font-mono text-xs text-muted">
                      {new Date(r.created_at).toLocaleString()}
                    </td>
                    <td className="py-3 pr-3">
                      <StatusBadge status={r.status} />
                    </td>
                    <td className="py-3 pr-3">
                      {r.status === "pending" ? (
                        <Input
                          value={notes[r.id] || ""}
                          onChange={(e) => setNotes((p) => ({ ...p, [r.id]: e.target.value }))}
                          placeholder={t("notePlaceholder")}
                          className="h-8 min-w-44 text-xs"
                        />
                      ) : (
                        <div className="text-xs text-muted">
                          {r.admin_note || "—"}
                          {r.reviewed_by_username && (
                            <div className="font-mono text-[10px]">
                              {r.reviewed_by_username} · {r.reviewed_at ? new Date(r.reviewed_at).toLocaleString() : ""}
                            </div>
                          )}
                        </div>
                      )}
                    </td>
                    <td className="py-3 text-right">
                      {r.status === "pending" ? (
                        <div className="inline-flex items-center gap-1.5">
                          <Button
                            size="sm"
                            disabled={decide.isPending}
                            onClick={() => decide.mutate({ id: r.id, action: "approve", note: notes[r.id] || "" })}
                          >
                            {t("approveRequest")}
                          </Button>
                          <Button
                            size="sm"
                            variant="danger"
                            disabled={decide.isPending}
                            onClick={() => decide.mutate({ id: r.id, action: "reject", note: notes[r.id] || "" })}
                          >
                            {t("rejectRequest")}
                          </Button>
                        </div>
                      ) : (
                        <span className="text-xs text-muted">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
