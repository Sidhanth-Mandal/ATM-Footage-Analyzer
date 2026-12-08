import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { patch } from "../api/client";
import type { Language, Role, UserWithLang } from "../api/types";
import { useAuth } from "../auth";
import { en, type TranslationKey } from "./en";
import { hi } from "./hi";
import { raj } from "./raj";

const DICTS = { en, hi, raj } as const;
const LANG_KEY = "atmcctv.lang";

function isLanguage(v: unknown): v is Language {
  return v === "en" || v === "hi" || v === "raj";
}

function readStoredLang(): Language {
  try {
    const v = localStorage.getItem(LANG_KEY);
    if (isLanguage(v)) return v;
  } catch {
    /* ignore */
  }
  return "en";
}

interface I18nCtx {
  lang: Language;
  setLang: (l: Language, persistServer?: boolean) => Promise<void>;
  t: (key: TranslationKey, vars?: Record<string, string | number>) => string;
  roleLabel: (role?: string | null) => string;
  statusLabel: (status: string) => string;
  flagLabel: (flag: string) => string;
}

const Ctx = createContext<I18nCtx>(null as unknown as I18nCtx);

export function I18nProvider({ children }: { children: ReactNode }) {
  const { user, setUserLanguage } = useAuth();
  const [lang, setLangState] = useState<Language>(readStoredLang);
  const changedPreLogin = useRef(false);
  const lastUserId = useRef<number | null>(null);

  useEffect(() => {
    document.documentElement.lang = lang === "raj" ? "hi" : lang;
  }, [lang]);

  useEffect(() => {
    const u = user as UserWithLang | null;
    if (!u) {
      lastUserId.current = null;
      return;
    }
    if (lastUserId.current !== u.id) {
      lastUserId.current = u.id;
      if (changedPreLogin.current) {
        changedPreLogin.current = false;
        patch<UserWithLang>("/auth/preferences", { language: lang })
          .then((updated) => setUserLanguage(updated.language || lang))
          .catch(() => {});
      } else if (isLanguage(u.language) && u.language !== lang) {
        setLangState(u.language);
        try {
          localStorage.setItem(LANG_KEY, u.language);
        } catch {
          /* ignore */
        }
      }
    }
  }, [user, lang, setUserLanguage]);

  const setLang = useCallback(
    async (next: Language, persistServer = true) => {
      setLangState(next);
      try {
        localStorage.setItem(LANG_KEY, next);
      } catch {
        /* ignore */
      }
      if (!user) {
        changedPreLogin.current = true;
        return;
      }
      if (persistServer) {
        const updated = await patch<UserWithLang>("/auth/preferences", { language: next });
        setUserLanguage(updated.language || next);
      }
    },
    [user, setUserLanguage],
  );

  const t = useCallback(
    (key: TranslationKey, vars?: Record<string, string | number>) => {
      let s: string = DICTS[lang][key] ?? en[key] ?? key;
      if (vars) {
        for (const [k, v] of Object.entries(vars)) {
          s = s.replaceAll(`{${k}}`, String(v));
        }
      }
      return s;
    },
    [lang],
  );

  const roleLabel = useCallback(
    (role?: string | null) => {
      const r = (role || "") as Role;
      if (r === "admin") return t("roleAdmin");
      if (r === "investigator") return t("roleInvestigator");
      if (r === "viewer") return t("roleViewer");
      return role || "";
    },
    [t],
  );

  const statusLabel = useCallback(
    (status: string) => {
      const k = `status_${status}` as TranslationKey;
      return k in en ? t(k) : status;
    },
    [t],
  );

  const flagLabel = useCallback(
    (flag: string) => {
      const k = `flag_${flag}` as TranslationKey;
      return k in en ? t(k) : flag;
    },
    [t],
  );

  return <Ctx.Provider value={{ lang, setLang, t, roleLabel, statusLabel, flagLabel }}>{children}</Ctx.Provider>;
}

export const useI18n = () => useContext(Ctx);
export type { TranslationKey };
