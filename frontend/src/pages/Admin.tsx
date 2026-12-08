import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { z } from "zod";
import { fmtErr, get, patch, post, put } from "../api/client";
import type { AuditOut, CaseOut, PasswordResetRequestOut, UserOut, VerifyOut } from "../api/types";
import { Badge, Button, buttonClass, Card, ErrorBox, Input, Label, Mono, PageHeader, Section, Select, Spinner, th, tr } from "../components/ui";
import { useI18n } from "../i18n";

function UserTable() {
  const { t, roleLabel } = useI18n();
  const qc = useQueryClient();
  const users = useQuery({ queryKey: ["users"], queryFn: () => get<UserOut[]>("/users") });
  const [f, setF] = useState({ username: "", password: "", role: "investigator" });
  const [err, setErr] = useState<string | null>(null);
  const userSchema = z.object({
    username: z.string().regex(/^[A-Za-z0-9_.-]{3,64}$/, t("errUserUsername")),
    password: z.string().min(10, t("errUserPassword")),
    role: z.enum(["viewer", "investigator", "admin"]),
  });
  const create = useMutation({
    mutationFn: (b: object) => post<UserOut>("/users", b),
    onSuccess: () => {
      setF({ username: "", password: "", role: "investigator" });
      setErr(null);
      qc.invalidateQueries({ queryKey: ["users"] });
    },
    onError: (e) => setErr(fmtErr(e)),
  });
  const upd = useMutation({
    mutationFn: ({ id, body }: { id: number; body: object }) => patch<UserOut>(`/users/${id}`, body),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["users"] }),
    onError: (e) => setErr(fmtErr(e)),
  });
  return (
    <Card title={t("usersTitle")}>
      <table className="mb-4 w-full text-sm">
        <tbody>
          {(users.data || []).map((u) => (
            <tr key={u.id} className={tr}>
              <td className="py-2 pr-3">{u.username}</td>
              <td>
                <Select value={u.role} onChange={(e) => upd.mutate({ id: u.id, body: { role: e.target.value } })}>
                  <option value="viewer">{roleLabel("viewer")}</option>
                  <option value="investigator">{roleLabel("investigator")}</option>
                  <option value="admin">{roleLabel("admin")}</option>
                </Select>
              </td>
              <td className="pr-3">{u.is_active ? <Badge tone="green">{t("active")}</Badge> : <Badge tone="red">{t("disabled")}</Badge>}</td>
              <td className="text-right">
                <Button size="sm" variant="ghost" onClick={() => upd.mutate({ id: u.id, body: { is_active: !u.is_active } })}>
                  {u.is_active ? t("disable") : t("enable")}
                </Button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <form
        className="grid grid-cols-4 items-end gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          const v = userSchema.safeParse(f);
          if (!v.success) return setErr(v.error.issues[0].message);
          create.mutate(v.data);
        }}
      >
        <div>
          <Label>{t("username")}</Label>
          <Input value={f.username} onChange={(e) => setF({ ...f, username: e.target.value })} />
        </div>
        <div>
          <Label>{t("password")}</Label>
          <Input type="password" value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} />
        </div>
        <div>
          <Label>{t("role")}</Label>
          <Select value={f.role} onChange={(e) => setF({ ...f, role: e.target.value })} className="w-full">
            <option value="viewer">{roleLabel("viewer")}</option>
            <option value="investigator">{roleLabel("investigator")}</option>
            <option value="admin">{roleLabel("admin")}</option>
          </Select>
        </div>
        <Button>{t("addUser")}</Button>
      </form>
      {err && <ErrorBox error={err} />}
    </Card>
  );
}

function MembershipEditor() {
  const { t, roleLabel } = useI18n();
  const qc = useQueryClient();
  const cases = useQuery({ queryKey: ["cases"], queryFn: () => get<CaseOut[]>("/cases") });
  const users = useQuery({ queryKey: ["users"], queryFn: () => get<UserOut[]>("/users") });
  const [caseId, setCaseId] = useState("");
  const c = cases.data?.find((x) => x.id === caseId);
  const m = useMutation({
    mutationFn: (ids: number[]) => put<CaseOut>(`/cases/${caseId}/members`, { user_ids: ids }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["cases"] }),
  });
  return (
    <Card title={t("caseAccessTitle")} description={t("caseAccessDesc")}>
      <Select value={caseId} onChange={(e) => setCaseId(e.target.value)} className="mb-3 w-full">
        <option value="">{t("chooseCase")}</option>
        {(cases.data || []).map((x) => (
          <option key={x.id} value={x.id}>
            {x.ref_no}: {x.title}
          </option>
        ))}
      </Select>
      {c && (
        <div className="space-y-1">
          {(users.data || []).map((u) => {
            const on = (c.member_ids || []).includes(u.id);
            return (
              <label key={u.id} className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  checked={on}
                  onChange={() => m.mutate(on ? c.member_ids!.filter((x) => x !== u.id) : [...(c.member_ids || []), u.id])}
                />
                {u.username} <span className="font-mono text-xs text-muted">{roleLabel(u.role)}</span>
              </label>
            );
          })}
        </div>
      )}
      {m.error && <ErrorBox error={fmtErr(m.error)} />}
    </Card>
  );
}

function AuditTable() {
  const { t, roleLabel } = useI18n();
  const [action, setAction] = useState("");
  const q = useQuery({ queryKey: ["audit", action], queryFn: () => get<AuditOut[]>(`/audit?limit=300${action ? `&action=${encodeURIComponent(action)}` : ""}`) });
  const [v, setV] = useState<VerifyOut | null>(null);
  const verify = useMutation({ mutationFn: () => get<VerifyOut>("/audit/verify"), onSuccess: setV });
  return (
    <Card
      title={t("auditLogTitle")}
      actions={
        <>
          <Input placeholder={t("filterActionPlaceholder")} aria-label={t("filterActionPlaceholder")} value={action} onChange={(e) => setAction(e.target.value)} className="h-8 w-56 text-xs" />
          <Button size="sm" onClick={() => verify.mutate()} disabled={verify.isPending}>
            {t("verifyChain")}
          </Button>
        </>
      }
    >
      {v && (
        <div className={`mb-3 rounded-control border px-3 py-2 text-sm ${v.ok ? "border-ok/40 bg-ok/10 text-ok" : "border-err/40 bg-err/10 text-err"}`}>
          {v.ok
            ? t("chainIntact", { checked: v.checked, head: v.head?.slice(0, 16) || "" })
            : t("chainBroken", { id: v.first_bad_id ?? "", reason: v.reason || "" })}
        </div>
      )}
      {q.isLoading ? (
        <Spinner />
      ) : (
        <div className="max-h-[480px] overflow-y-auto">
          <table className="w-full text-xs">
            <thead className="sticky top-0 bg-surface">
              <tr>
                <th className={th}>{t("colHashNum")}</th>
                <th className={th}>{t("colTimeUtc")}</th>
                <th className={th}>{t("colUser")}</th>
                <th className={th}>{t("colAction")}</th>
                <th className={th}>{t("colObject")}</th>
                <th className={th}>{t("colDetails")}</th>
                <th className={th}>{t("colHash")}</th>
              </tr>
            </thead>
            <tbody>
              {(q.data || []).map((e) => (
                <tr key={e.id} className={`${tr} align-top`}>
                  <td className="py-1.5 pr-3 font-mono text-muted">{e.id}</td>
                  <td className="whitespace-nowrap pr-3 font-mono">{e.ts.slice(0, 19).replace("T", " ")}</td>
                  <td className="pr-3">
                    {e.user_id ?? "-"} <span className="text-muted">{e.role ? roleLabel(e.role) : ""}</span>
                  </td>
                  <td className="pr-3 font-medium">{e.action}</td>
                  <td className="pr-3">
                    {e.object_type} <span className="font-mono text-muted">{e.object_id?.slice(0, 12)}</span>
                  </td>
                  <td className="max-w-md truncate pr-3 text-muted" title={JSON.stringify(e.details)}>
                    {JSON.stringify(e.details)}
                  </td>
                  <td>
                    <Mono>{e.hash.slice(0, 10)}</Mono>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

export default function Admin() {
  const { t } = useI18n();
  const pendingQ = useQuery({
    queryKey: ["admin-reset-requests", "pending"],
    queryFn: () => get<PasswordResetRequestOut[]>("/admin/password-reset-requests?status=pending"),
  });
  const pendingCount = pendingQ.data?.length ?? 0;

  return (
    <div className="space-y-6">
      <PageHeader
        title={t("adminTitle")}
        description={t("adminDesc")}
        actions={
          <Link to="/admin/requests" className={buttonClass(pendingCount > 0 ? "primary" : "outline")}>
            {t("openRequestsPage")}
            {pendingCount > 0 && <Badge tone="amber">{pendingCount}</Badge>}
          </Link>
        }
      />
      <Section title={t("usersAndAccessTitle")}>
        <div className="grid gap-4 lg:grid-cols-2">
          <UserTable />
          <MembershipEditor />
        </div>
      </Section>
      <Section title={t("auditLogSectionTitle")} description={t("auditLogSectionDesc")}>
        <AuditTable />
      </Section>
    </div>
  );
}
