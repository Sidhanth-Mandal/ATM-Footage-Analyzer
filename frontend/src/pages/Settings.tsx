import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { z } from "zod";
import { fmtErr, get, post } from "../api/client";
import type { Language, PasswordResetRequestOut } from "../api/types";
import { useAuth } from "../auth";
import { Badge, Button, buttonClass, Card, cn, Empty, ErrorBox, Input, Label, PageHeader, Section, Spinner } from "../components/ui";
import { useI18n } from "../i18n";

const LANGS: { id: Language; titleKey: "langEnName" | "langHiName" | "langRajName"; nativeKey: "langEnNative" | "langHiNative" | "langRajNative"; code: string }[] = [
  { id: "en", titleKey: "langEnName", nativeKey: "langEnNative", code: "EN" },
  { id: "hi", titleKey: "langHiName", nativeKey: "langHiNative", code: "HI" },
  { id: "raj", titleKey: "langRajName", nativeKey: "langRajNative", code: "RAJ" },
];

function LanguageCard() {
  const { lang, setLang, t } = useI18n();
  const [saved, setSaved] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const choose = async (next: Language) => {
    if (busy || next === lang) return;
    setBusy(true);
    setErr(null);
    setSaved(false);
    try {
      await setLang(next, true);
      setSaved(true);
    } catch (e) {
      setErr(fmtErr(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card title={t("languageSectionTitle")} description={t("languageSectionDesc")}>
      <div className="grid gap-3 sm:grid-cols-3">
        {LANGS.map((o) => {
          const active = lang === o.id;
          return (
            <button
              key={o.id}
              type="button"
              disabled={busy}
              onClick={() => void choose(o.id)}
              aria-pressed={active}
              className={cn(
                "flex items-center justify-between rounded-card border p-4 text-left transition-all focus:outline-none focus-visible:ring-2 focus-visible:ring-accent",
                active ? "border-accent bg-accent/10 ring-1 ring-accent" : "border-line bg-surface hover:bg-raised/60",
              )}
            >
              <div>
                <div className="text-sm font-semibold text-fg">{t(o.nativeKey)}</div>
                <div className="mt-0.5 text-xs text-muted">{t(o.titleKey)}</div>
              </div>
              <span
                className={cn(
                  "rounded-full px-2 py-0.5 font-mono text-[11px] font-semibold",
                  active ? "bg-accent text-white" : "bg-raised text-muted",
                )}
              >
                {o.code}
              </span>
            </button>
          );
        })}
      </div>
      {saved && (
        <div className="mt-3 rounded-control border border-ok/40 bg-ok/10 px-3 py-2 text-xs text-ok">
          {t("languageSaved")}
        </div>
      )}
      {err && <ErrorBox error={err} />}
    </Card>
  );
}

function RequestStatusBadge({ status }: { status: PasswordResetRequestOut["status"] }) {
  const { t } = useI18n();
  if (status === "approved") return <Badge tone="green">{t("approved")}</Badge>;
  if (status === "rejected") return <Badge tone="red">{t("rejected")}</Badge>;
  return <Badge tone="amber">{t("pending")}</Badge>;
}

function InvestigatorResetSection() {
  const { t } = useI18n();
  const qc = useQueryClient();
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [reason, setReason] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [doneMsg, setDoneMsg] = useState<string | null>(null);

  const history = useQuery({
    queryKey: ["my-reset-requests"],
    queryFn: () => get<PasswordResetRequestOut[]>("/auth/password-reset-requests/mine"),
  });

  const submitReq = useMutation({
    mutationFn: (body: { new_password: string; reason: string }) =>
      post<PasswordResetRequestOut>("/auth/password-reset-requests", body),
    onSuccess: () => {
      setNewPassword("");
      setConfirmPassword("");
      setReason("");
      setErr(null);
      setDoneMsg(t("resetPwSubmitted"));
      qc.invalidateQueries({ queryKey: ["my-reset-requests"] });
    },
    onError: (e) => {
      setDoneMsg(null);
      setErr(fmtErr(e));
    },
  });

  const schema = z.object({
    new_password: z.string().min(10, t("errPasswordMin")),
    reason: z.string().max(500),
  });

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setDoneMsg(null);
    const v = schema.safeParse({ new_password: newPassword, reason });
    if (!v.success) return setErr(v.error.issues[0].message);
    if (newPassword !== confirmPassword) return setErr(t("errPasswordMatch"));
    setErr(null);
    submitReq.mutate(v.data);
  };

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title={t("resetPwTitle")} description={t("resetPwDesc")}>
        <form onSubmit={onSubmit} className="space-y-4">
          <div>
            <Label>{t("resetPwNewLabel")}</Label>
            <Input
              type="password"
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
              autoComplete="new-password"
            />
          </div>
          <div>
            <Label>{t("resetPwConfirmLabel")}</Label>
            <Input
              type="password"
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              autoComplete="new-password"
            />
          </div>
          <div>
            <Label>{t("resetPwReasonLabel")}</Label>
            <Input
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              placeholder={t("resetPwReasonPlaceholder")}
              maxLength={500}
            />
          </div>
          {err && <ErrorBox error={err} />}
          {doneMsg && (
            <div className="rounded-control border border-ok/40 bg-ok/10 px-3 py-2 text-sm text-ok">
              {doneMsg}
            </div>
          )}
          <Button disabled={submitReq.isPending}>
            {submitReq.isPending ? t("resetPwSending") : t("resetPwSubmit")}
          </Button>
        </form>
      </Card>

      <Card title={t("resetPwHistoryTitle")}>
        {history.isLoading ? (
          <Spinner />
        ) : history.error ? (
          <ErrorBox error={fmtErr(history.error)} />
        ) : !history.data?.length ? (
          <Empty>{t("resetPwNoHistory")}</Empty>
        ) : (
          <ul className="divide-y divide-line">
            {history.data.map((r) => (
              <li key={r.id} className="space-y-1.5 py-3 first:pt-0 last:pb-0 text-sm">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-xs text-muted">#{r.id}</span>
                  <RequestStatusBadge status={r.status} />
                </div>
                {r.reason && <div className="text-fg">{r.reason}</div>}
                <div className="text-xs text-muted">
                  {t("resetPwRequestedAt")}: <span className="font-mono">{new Date(r.created_at).toLocaleString()}</span>
                </div>
                {r.reviewed_at && (
                  <div className="text-xs text-muted">
                    {t("resetPwReviewedAt")}: <span className="font-mono">{new Date(r.reviewed_at).toLocaleString()}</span>
                    {r.reviewed_by_username && ` · ${t("resetPwReviewedBy")}: ${r.reviewed_by_username}`}
                  </div>
                )}
                {r.admin_note && (
                  <div className="rounded-control bg-raised px-2.5 py-1.5 text-xs text-fg">
                    <span className="font-medium">{t("resetPwAdminNote")}:</span> {r.admin_note}
                  </div>
                )}
              </li>
            ))}
          </ul>
        )}
      </Card>
    </div>
  );
}

function AdminSecuritySection() {
  const { t } = useI18n();
  const [cur, setCur] = useState("");
  const [nw, setNw] = useState("");
  const [cf, setCf] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [ok, setOk] = useState(false);

  const pendingQ = useQuery({
    queryKey: ["admin-reset-requests", "pending"],
    queryFn: () => get<PasswordResetRequestOut[]>("/admin/password-reset-requests?status=pending"),
  });

  const upd = useMutation({
    mutationFn: (body: { current_password: string; new_password: string }) => post("/auth/change-password", body),
    onSuccess: () => {
      setCur("");
      setNw("");
      setCf("");
      setErr(null);
      setOk(true);
    },
    onError: (e) => {
      setOk(false);
      setErr(fmtErr(e));
    },
  });

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setOk(false);
    if (!cur) return setErr(t("errPasswordReq"));
    if (nw.length < 10) return setErr(t("errPasswordMin"));
    if (nw !== cf) return setErr(t("errPasswordMatch"));
    setErr(null);
    upd.mutate({ current_password: cur, new_password: nw });
  };

  const pendingCount = pendingQ.data?.length ?? 0;

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title={t("adminPwTitle")} description={t("adminPwDesc")}>
        <form onSubmit={onSubmit} className="space-y-4">
          <div>
            <Label>{t("adminPwCurrentLabel")}</Label>
            <Input type="password" value={cur} onChange={(e) => setCur(e.target.value)} autoComplete="current-password" />
          </div>
          <div>
            <Label>{t("adminPwNewLabel")}</Label>
            <Input type="password" value={nw} onChange={(e) => setNw(e.target.value)} autoComplete="new-password" />
          </div>
          <div>
            <Label>{t("adminPwConfirmLabel")}</Label>
            <Input type="password" value={cf} onChange={(e) => setCf(e.target.value)} autoComplete="new-password" />
          </div>
          {err && <ErrorBox error={err} />}
          {ok && (
            <div className="rounded-control border border-ok/40 bg-ok/10 px-3 py-2 text-sm text-ok">
              {t("adminPwUpdated")}
            </div>
          )}
          <Button disabled={upd.isPending}>{t("adminPwSubmit")}</Button>
        </form>
      </Card>

      <Card title={t("adminRequestsBanner")} description={t("adminRequestsBannerDesc")}>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <Badge tone={pendingCount > 0 ? "amber" : "neutral"}>
              {t("pendingBadgeCount", { count: pendingCount })}
            </Badge>
          </div>
          <Link to="/admin/requests" className={buttonClass("primary")}>
            {t("openRequestsPage")}
          </Link>
        </div>
      </Card>
    </div>
  );
}

export default function Settings() {
  const { user, can } = useAuth();
  const { t } = useI18n();

  return (
    <div className="space-y-6">
      <PageHeader title={t("settingsTitle")} description={t("settingsDesc")} />
      <Section title={t("languageSectionTitle")}>
        <LanguageCard />
      </Section>
      <Section title={t("securitySectionTitle")}>
        {user?.role === "admin" ? (
          <AdminSecuritySection />
        ) : can("investigator") ? (
          <InvestigatorResetSection />
        ) : (
          <Card>
            <p className="text-sm text-muted">{t("resetPwViewerNotice")}</p>
          </Card>
        )}
      </Section>
    </div>
  );
}
