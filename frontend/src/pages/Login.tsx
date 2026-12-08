import { useEffect, useState } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { z } from "zod";
import { fmtErr } from "../api/client";
import type { Language } from "../api/types";
import { useAuth } from "../auth";
import { Button, cn, ErrorBox, Input, Label } from "../components/ui";
import { useI18n } from "../i18n";
import { SECURITY_QUOTES } from "../i18n/quotes";

type SignupRole = "investigator" | "admin";

const LANG_OPTIONS: { id: Language; label: string }[] = [
  { id: "en", label: "English" },
  { id: "hi", label: "हिन्दी" },
  { id: "raj", label: "राजस्थानी" },
];

function SlidingQuotesPanel() {
  const { lang, t } = useI18n();
  const [idx, setIdx] = useState(0);
  const [paused, setPaused] = useState(false);
  const count = SECURITY_QUOTES.length;

  useEffect(() => {
    if (paused) return;
    const id = setInterval(() => {
      setIdx((prev) => (prev + 1) % count);
    }, 5500);
    return () => clearInterval(id);
  }, [paused, count]);

  return (
    <div
      className="relative hidden flex-1 flex-col justify-between overflow-hidden bg-accent p-12 text-white lg:flex"
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
    >
      {/* Subtle decorative glow */}
      <div
        aria-hidden
        className="pointer-events-none absolute -right-24 -top-24 h-96 w-96 rounded-full bg-white/5 blur-3xl"
      />
      <div
        aria-hidden
        className="pointer-events-none absolute -bottom-32 -left-16 h-80 w-80 rounded-full bg-black/15 blur-3xl"
      />

      {/* Top header */}
      <div className="relative z-10 flex items-center gap-2.5">
        <span className="inline-flex h-2 w-2 rounded-full bg-white/90" />
        <span className="font-mono text-xs uppercase tracking-[0.18em] text-white/85">
          {t("r4cHeader")}
        </span>
      </div>

      {/* Sliding Quotes & Agendas Carousel */}
      <div className="relative z-10 my-auto max-w-xl py-8">
        <div className="overflow-hidden rounded-card border border-white/15 bg-white/10 backdrop-blur-sm">
          <div
            className="flex transition-transform duration-700 ease-in-out"
            style={{ transform: `translateX(-${idx * 100}%)` }}
          >
            {SECURITY_QUOTES.map((item, i) => (
              <div key={i} className="w-full shrink-0 p-7">
                <div className="mb-3 inline-flex items-center rounded-full border border-white/25 bg-white/10 px-3 py-1 font-mono text-[11px] uppercase tracking-wider text-white/95">
                  {item.tag[lang]}
                </div>
                <blockquote className="text-xl font-medium leading-relaxed text-white">
                  “{item.quote[lang]}”
                </blockquote>
                <div className="mt-4 text-xs font-semibold uppercase tracking-wider text-white/90">
                  — {item.author[lang]}
                </div>
                <p className="mt-2.5 border-t border-white/15 pt-2.5 text-xs leading-relaxed text-white/80">
                  {item.agenda[lang]}
                </p>
              </div>
            ))}
          </div>
        </div>

        {/* Carousel dots & controls */}
        <div className="mt-4 flex items-center justify-between gap-4">
          <div className="flex items-center gap-1.5" role="tablist" aria-label="Security quotes">
            {SECURITY_QUOTES.map((_, i) => (
              <button
                key={i}
                type="button"
                role="tab"
                aria-selected={i === idx}
                aria-label={`Slide ${i + 1}`}
                onClick={() => setIdx(i)}
                className={cn(
                  "h-1.5 rounded-full transition-all duration-300",
                  i === idx ? "w-7 bg-white" : "w-2 bg-white/35 hover:bg-white/60",
                )}
              />
            ))}
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setIdx((prev) => (prev - 1 + count) % count)}
              aria-label={t("prevQuote")}
              className="flex h-7 w-7 items-center justify-center rounded-full border border-white/25 bg-white/10 text-xs text-white transition-colors hover:bg-white/20"
            >
              ‹
            </button>
            <button
              type="button"
              onClick={() => setIdx((prev) => (prev + 1) % count)}
              aria-label={t("nextQuote")}
              className="flex h-7 w-7 items-center justify-center rounded-full border border-white/25 bg-white/10 text-xs text-white transition-colors hover:bg-white/20"
            >
              ›
            </button>
          </div>
        </div>
      </div>

      {/* Bottom branding */}
      <div className="relative z-10">
        <div className="text-3xl font-semibold tracking-tight text-white">{t("brandTitle")}</div>
        <div className="mt-1 max-w-sm text-sm text-white/80">{t("loginTagline")}</div>
      </div>
    </div>
  );
}

export default function Login() {
  const { login, signup, user } = useAuth();
  const { lang, setLang, t } = useI18n();
  const nav = useNavigate();
  const loc = useLocation() as { state?: { from?: string } };
  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [username, setU] = useState("");
  const [password, setP] = useState("");
  const [confirm, setC] = useState("");
  const [role, setRole] = useState<SignupRole>("investigator");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (user) return <Navigate to={loc.state?.from || "/cases"} replace />;

  const signinSchema = z.object({
    username: z.string().min(1, t("errUsernameReq")),
    password: z.string().min(1, t("errPasswordReq")),
  });
  const signupSchema = z.object({
    username: z.string().min(3, t("errUsernameMin")).regex(/^[A-Za-z0-9_.-]+$/, t("errUsernameRegex")),
    password: z.string().min(10, t("errPasswordMin")),
  });

  const isSignup = mode === "signup";
  const switchMode = () => {
    setMode(isSignup ? "signin" : "signup");
    setErr(null);
    setP("");
    setC("");
  };

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    const v = (isSignup ? signupSchema : signinSchema).safeParse({ username, password });
    if (!v.success) return setErr(v.error.issues[0].message);
    if (isSignup && password !== confirm) return setErr(t("errPasswordMatch"));
    setBusy(true);
    setErr(null);
    try {
      if (isSignup) await signup(username, password, role);
      else await login(username, password);
      nav(loc.state?.from || "/cases", { replace: true });
    } catch (e) {
      setErr(fmtErr(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex h-full bg-bg">
      <SlidingQuotesPanel />
      <div className="relative flex flex-1 items-center justify-center p-6">
        <div className="absolute right-6 top-6 flex items-center gap-1 rounded-control border border-line bg-surface p-1 text-xs">
          {LANG_OPTIONS.map((o) => (
            <button
              key={o.id}
              type="button"
              onClick={() => void setLang(o.id, false)}
              className={cn(
                "rounded-[7px] px-2.5 py-1 font-medium transition-colors",
                lang === o.id ? "bg-accent text-white" : "text-muted hover:bg-raised hover:text-fg",
              )}
            >
              {o.label}
            </button>
          ))}
        </div>

        <form onSubmit={submit} className="w-full max-w-sm space-y-5 rounded-card border border-line bg-surface p-8">
          <div>
            <h1 className="text-xl font-semibold">{isSignup ? t("createAccount") : t("signIn")}</h1>
            <p className="mt-1 text-sm text-muted">{t("localToolNotice")}</p>
          </div>
          <div>
            <Label>{t("username")}</Label>
            <Input autoFocus value={username} onChange={(e) => setU(e.target.value)} autoComplete="username" />
          </div>
          <div>
            <Label>{t("password")}</Label>
            <Input
              type="password"
              value={password}
              onChange={(e) => setP(e.target.value)}
              autoComplete={isSignup ? "new-password" : "current-password"}
            />
          </div>
          {isSignup && (
            <>
              <div>
                <Label>{t("confirmPassword")}</Label>
                <Input
                  type="password"
                  value={confirm}
                  onChange={(e) => setC(e.target.value)}
                  autoComplete="new-password"
                />
              </div>
              <div>
                <Label>{t("role")}</Label>
                <select
                  aria-label="role"
                  value={role}
                  onChange={(e) => setRole(e.target.value as SignupRole)}
                  className="h-9 w-full rounded-control border border-line bg-surface px-3 text-sm text-fg focus:border-accent focus:outline-none focus:ring-1 focus:ring-accent"
                >
                  <option value="investigator">{t("roleInvestigator")}</option>
                  <option value="admin">{t("roleAdmin")}</option>
                </select>
                <p className="mt-1.5 text-xs text-muted">
                  {role === "investigator" ? t("roleHelpInvestigator") : t("roleHelpAdmin")}
                </p>
              </div>
            </>
          )}
          {err && <ErrorBox error={err} />}
          <Button className="w-full" disabled={busy}>
            {busy ? (isSignup ? t("creatingAccount") : t("signingIn")) : isSignup ? t("createAccount") : t("signIn")}
          </Button>
          <p className="text-center text-sm text-muted">
            {isSignup ? t("alreadyHaveAccount") : t("noAccountYet")}{" "}
            <button type="button" onClick={switchMode} className="text-accent hover:underline">
              {isSignup ? t("signIn") : t("signUp")}
            </button>
          </p>
        </form>
      </div>
    </div>
  );
}
