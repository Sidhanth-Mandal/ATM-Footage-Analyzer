import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { fmtErr, get, post } from "../api/client";
import type { AppearanceHitOut, AppearanceSearchOut, CaseOut } from "../api/types";
import { AttrChips, KeyframeStrip, RiskBadge } from "../components/appearance";
import { AuthImg, fmtTime } from "../components/face";
import { Badge, Button, buttonClass, Card, Details, Empty, ErrorBox, Input, KV, Label, PageHeader, Select, Spinner } from "../components/ui";
import { CaseFrame } from "../components/workflow";
import { useI18n } from "../i18n";

const EXAMPLES = ["blue shirt", "backpack", "white t-shirt blue jeans", "helmet", "glasses"];

function ParsedFilters({ parsed }: { parsed: Record<string, unknown> }) {
  const { t } = useI18n();
  const chips: string[] = [];
  const colours = (parsed.colours as [string[], string | null][] | undefined) || [];
  for (const [cols, kind] of colours) {
    if (cols?.length) chips.push(`${cols[0].replaceAll("_", " ")}${kind ? ` (${kind})` : ""}`);
  }
  for (const g of (parsed.garments as string[] | undefined) || []) chips.push(g);
  for (const it of (parsed.items as string[] | undefined) || []) chips.push(it);
  for (const f of (parsed.features as string[] | undefined) || []) chips.push(f);
  if (parsed.gender) chips.push(String(parsed.gender));
  if (parsed.age) chips.push(String(parsed.age).replaceAll("_", " "));
  if (parsed.concealment) chips.push("face concealment");
  if (!chips.length) return null;
  return (
    <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs">
      <span className="font-mono text-[11px] uppercase tracking-wide text-muted">{t("parsedQueryLabel")}:</span>
      {chips.map((c, i) => (
        <Badge key={i} tone="accent">
          {c}
        </Badge>
      ))}
    </div>
  );
}

function HitCard({ hit, upper }: { hit: AppearanceHitOut; upper: boolean }) {
  const { t } = useI18n();
  const kfs = hit.keyframes || [];
  const lead = kfs[0];
  const parts = Object.entries(hit.parts || {}).filter(([, v]) => v != null);
  return (
    <Card>
      <div className="flex flex-wrap gap-4">
        <div className="shrink-0">
          {lead ? (
            <AuthImg
              path={upper && lead.upper_url ? lead.upper_url : lead.url}
              className="h-40 w-28 rounded-control border border-line object-cover bg-black"
            />
          ) : (
            <div className="h-40 w-28 rounded-control border border-line bg-raised" />
          )}
        </div>
        <div className="min-w-0 flex-1 space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone="accent" className="font-mono">
              {(hit.score * 100).toFixed(0)}% ({hit.score.toFixed(3)})
            </Badge>
            <span className="text-sm font-semibold text-fg">
              {hit.clip_name} · {t("personLower")} #{hit.track_no}
            </span>
            <RiskBadge level={hit.risk_level} score={hit.risk_score} />
            {hit.spectral === "NIR_GRAYSCALE" && <Badge tone="neutral">IR</Badge>}
          </div>
          <div className="font-mono text-xs text-muted">
            {fmtTime(hit.t_start)}–{fmtTime(hit.t_end)}
            {hit.wall_start ? ` · ${hit.wall_start.replace("T", " ").slice(0, 19)}` : ""}
          </div>
          {hit.summary && <p className="text-sm text-fg">{hit.summary}</p>}
          {!!hit.matched?.length && (
            <div className="flex flex-wrap items-center gap-1 text-xs">
              <span className="font-mono text-[11px] uppercase tracking-wide text-muted">{t("matchedTermsLabel")}:</span>
              {hit.matched.map((m, i) => (
                <Badge key={i} tone="green">
                  {m}
                </Badge>
              ))}
            </div>
          )}
          <AttrChips attrs={hit.attrs} flags={hit.flags} />
          {kfs.length > 1 && <KeyframeStrip keyframes={kfs.slice(1)} upper={upper} sizeClass="h-16 w-12" />}
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <Link to={`/tracks/${hit.track_id}/faces`} className={buttonClass("outline", "sm")}>
              {t("viewTrackBtn")}
            </Link>
            <Link to={`/clips/${hit.clip_id}/setup#people`} className={buttonClass("ghost", "sm")}>
              {t("openClipBtn")}
            </Link>
            {!!parts.length && (
              <Details label={t("scorePartsLabel")} className="ml-auto">
                <KV items={parts.map(([k, v]) => [k, <span className="font-mono">{Number(v).toFixed(3)}</span>])} />
              </Details>
            )}
          </div>
        </div>
      </div>
    </Card>
  );
}

export default function PeopleSearch() {
  const { t } = useI18n();
  const [sp, setSp] = useSearchParams();
  const initialCase = sp.get("case_id") || "";
  const initialQ = sp.get("q") || "";
  const [query, setQuery] = useState(initialQ);
  const [caseId, setCaseId] = useState(initialCase);
  const [suspiciousOnly, setSuspiciousOnly] = useState(false);
  const [upper, setUpper] = useState(false);

  const casesQ = useQuery({ queryKey: ["cases"], queryFn: () => get<CaseOut[]>("/cases") });
  const search = useMutation({
    mutationFn: (qText: string) =>
      post<AppearanceSearchOut>("/appearance/search", {
        query: qText.trim(),
        case_id: caseId || null,
        top_k: 40,
        min_score: 0.3,
        suspicious_only: suspiciousOnly,
      }),
  });

  useEffect(() => {
    if (initialQ.trim()) {
      search.mutate(initialQ);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    const next = new URLSearchParams();
    if (caseId) next.set("case_id", caseId);
    next.set("q", query.trim());
    setSp(next, { replace: true });
    search.mutate(query);
  };

  const runExample = (ex: string) => {
    setQuery(ex);
    const next = new URLSearchParams();
    if (caseId) next.set("case_id", caseId);
    next.set("q", ex);
    setSp(next, { replace: true });
    search.mutate(ex);
  };

  const content = (
    <div className="space-y-6">
      <PageHeader title={t("peopleSearchTitle")} description={t("peopleSearchDesc")} />
      <Card>
        <form onSubmit={submit} className="space-y-3">
          <div className="flex flex-wrap gap-3">
            <div className="min-w-[260px] flex-1">
              <Label>{t("peopleSearchTitle")}</Label>
              <Input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder={t("peopleSearchPlaceholder")}
              />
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
            <div className="flex items-end">
              <Button type="submit" disabled={!query.trim() || search.isPending}>
                {search.isPending ? t("peopleSearchingBtn") : t("peopleSearchBtn")}
              </Button>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-muted">
            <label className="flex items-center gap-2 text-fg">
              <input
                type="checkbox"
                checked={suspiciousOnly}
                onChange={(e) => setSuspiciousOnly(e.target.checked)}
              />
              {t("suspiciousOnlyLabel")}
            </label>
            <label className="flex items-center gap-2 text-fg">
              <input type="checkbox" checked={upper} onChange={(e) => setUpper(e.target.checked)} />
              {t("upperCropLabel")}
            </label>
            <div className="flex flex-wrap items-center gap-1.5">
              {EXAMPLES.map((ex) => (
                <button
                  key={ex}
                  type="button"
                  onClick={() => runExample(ex)}
                  className="rounded-full border border-line px-2.5 py-0.5 text-[11px] text-muted hover:border-accent hover:text-accent"
                >
                  {ex}
                </button>
              ))}
            </div>
          </div>
        </form>
        {search.data && <ParsedFilters parsed={search.data.parsed} />}
        {search.error && <ErrorBox error={fmtErr(search.error)} />}
      </Card>

      {search.isPending && (
        <div className="flex items-center gap-3 text-sm text-muted">
          <Spinner /> {t("peopleSearchingBtn")}
        </div>
      )}

      {!search.data && !search.isPending && <Empty>{t("peopleSearchPromptEmpty")}</Empty>}

      {search.data && (
        <div className="space-y-3">
          <div className="font-mono text-xs text-muted">
            {t("peopleSearchStats", {
              hits: search.data.hits.length,
              searched: search.data.searched,
              ms: Math.round(search.data.took_ms),
            })}
          </div>
          {!search.data.hits.length ? (
            <Empty>{t("peopleSearchNoHits")}</Empty>
          ) : (
            <div className="space-y-3">
              {search.data.hits.map((hit) => (
                <HitCard key={hit.track_id} hit={hit} upper={upper} />
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );

  return caseId ? <CaseFrame caseId={caseId}>{content}</CaseFrame> : content;
}
