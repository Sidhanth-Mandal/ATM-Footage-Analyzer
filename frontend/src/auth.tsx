import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { get, mediaTokenValid, onMediaToken, post, refreshMediaToken, setUnauthorizedHandler, tokenStore } from "./api/client";
import type { Language, Role, TokenOut, UserWithLang } from "./api/types";

interface Auth {
  user: UserWithLang | null;
  ready: boolean;
  mediaReady: boolean;
  login: (u: string, p: string) => Promise<void>;
  signup: (u: string, p: string, role: "investigator" | "admin") => Promise<void>;
  logout: () => void;
  can: (min: Role) => boolean;
  setUserLanguage: (language: Language) => void;
}

const Ctx = createContext<Auth>(null as unknown as Auth);
const RANK: Record<Role, number> = { viewer: 0, investigator: 1, admin: 2 };

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<UserWithLang | null>(null);
  const [ready, setReady] = useState(false);
  const [mediaReady, setMediaReady] = useState(mediaTokenValid());
  const qc = useQueryClient();

  const logout = useCallback(() => {
    tokenStore.clear();
    setUser(null);
    qc.clear();
  }, [qc]);

  const setUserLanguage = useCallback((language: Language) => {
    setUser((prev) => (prev ? { ...prev, language } : prev));
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(() => logout());
    const off = onMediaToken(() => setMediaReady(true));
    if (tokenStore.get()) {
      get<UserWithLang>("/auth/me")
        .then(async (u) => {
          setUser(u);
          if (!mediaTokenValid()) await refreshMediaToken();
          setMediaReady(true);
        })
        .catch(() => tokenStore.clear())
        .finally(() => setReady(true));
    } else setReady(true);
    return () => {
      off();
    };
  }, [logout]);

  // refresh the short-lived media token every 20 minutes
  useEffect(() => {
    if (!user) return;
    const id = setInterval(() => refreshMediaToken().catch(() => {}), 20 * 60 * 1000);
    return () => clearInterval(id);
  }, [user]);

  const login = async (username: string, password: string) => {
    const t = await post<TokenOut>("/auth/login", { username, password });
    tokenStore.set(t.access_token);
    const me = await get<UserWithLang>("/auth/me");
    await refreshMediaToken();
    setMediaReady(true);
    setUser(me);
  };

  const signup = async (username: string, password: string, role: "investigator" | "admin") => {
    const t = await post<TokenOut>("/auth/signup", { username, password, role });
    tokenStore.set(t.access_token);
    const me = await get<UserWithLang>("/auth/me");
    await refreshMediaToken();
    setMediaReady(true);
    setUser(me);
  };

  const can = (min: Role) => !!user && RANK[user.role as Role] >= RANK[min];
  return <Ctx.Provider value={{ user, ready, mediaReady, login, signup, logout, can, setUserLanguage }}>{children}</Ctx.Provider>;
}

export const useAuth = () => useContext(Ctx);
