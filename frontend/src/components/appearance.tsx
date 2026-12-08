import { useState } from "react";
import type { KeyframeOut, PersonAttrs } from "../api/types";
import { useI18n, type TranslationKey } from "../i18n";
import { AuthImg, fmtTime } from "./face";
import { Badge, Dialog } from "./ui";

const fmtLabel = (s: string) => s.replaceAll("_", " ");

export function RiskBadge({ level, score }: { level?: string | null; score?: number | null }) {
  const { t } = useI18n();
  if (!level) return null;
  const tone =
    level === "critical" || level === "high"
      ? "red"
      : level === "medium"
        ? "amber"
        : level === "normal"
          ? "green"
          : "neutral";
  const key = `risk_${level}` as TranslationKey;
  const label = t(key);
  return (
    <Badge tone={tone}>
      {label}
      {score != null ? ` (${score})` : ""}
    </Badge>
  );
}

const SEVERE_PERSON_FLAGS = new Set([
  "FACE_CONCEALMENT_HELMET",
  "FACE_CONCEALMENT_MASK",
  "FACE_CONCEALMENT_CLOTH_WRAP",
  "WEAPON_CUE",
  "CRITICAL_EXTENDED_DWELL",
]);

export function AttrChips({ attrs, flags }: { attrs?: Record<string, unknown> | null; flags?: string[] }) {
  const a = (attrs || {}) as PersonAttrs;
  const garments = [
    [a.upper_color, a.upper_type],
    [a.outer_color, a.outer_type],
    [a.lower_color, a.lower_type],
    [a.footwear_color, a.footwear_type],
  ]
    .filter(([, typ]) => !!typ)
    .map(([col, typ]) => [col && col !== "ir_monochrome" ? fmtLabel(col) : null, fmtLabel(typ!)].filter(Boolean).join(" "));

  const items = [
    ...(a.indian_attire || []),
    ...(a.accessories || []),
    ...(a.carried_objects || []),
  ].map(fmtLabel);

  const traits = [
    a.gender ? fmtLabel(a.gender) : null,
    a.age_group ? fmtLabel(a.age_group) : null,
    a.upper_pattern && a.upper_pattern !== "solid" ? fmtLabel(a.upper_pattern) : null,
  ].filter(Boolean) as string[];

  const conceal = a.face_concealment && a.face_concealment !== "none" ? fmtLabel(a.face_concealment) : null;

  return (
    <div className="flex flex-wrap gap-1">
      {garments.map((g, i) => (
        <Badge key={`g-${i}`} tone="slate">
          {g}
        </Badge>
      ))}
      {items.map((it, i) => (
        <Badge key={`it-${i}`} tone="accent">
          {it}
        </Badge>
      ))}
      {conceal && <Badge tone="amber">{conceal}</Badge>}
      {traits.map((tr, i) => (
        <Badge key={`tr-${i}`} tone="neutral">
          {tr}
        </Badge>
      ))}
      {a.visible_text && <Badge tone="neutral">“{a.visible_text}”</Badge>}
      {(flags || []).map((f) => (
        <Badge key={`fl-${f}`} tone={SEVERE_PERSON_FLAGS.has(f) ? "red" : "amber"}>
          {fmtLabel(f.toLowerCase())}
        </Badge>
      ))}
    </div>
  );
}

export function KeyframeStrip({
  keyframes,
  upper = false,
  sizeClass = "h-28 w-20",
}: {
  keyframes: KeyframeOut[];
  upper?: boolean;
  sizeClass?: string;
}) {
  const { t } = useI18n();
  const [preview, setPreview] = useState<KeyframeOut | null>(null);
  if (!keyframes.length) return null;
  return (
    <>
      <div className="flex flex-wrap gap-2">
        {keyframes.map((k) => {
          const path = upper && k.upper_url ? k.upper_url : k.url;
          return (
            <button
              key={k.index}
              type="button"
              onClick={() => setPreview(k)}
              className="group text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-accent"
              title={`${fmtTime(k.pts)}${k.tier ? ` · ${fmtLabel(k.tier.toLowerCase())}` : ""}`}
            >
              <AuthImg
                path={path}
                className={`${sizeClass} rounded-control border border-line object-cover transition-opacity group-hover:opacity-90`}
              />
              <div className="mt-0.5 font-mono text-[10px] text-muted">{fmtTime(k.pts)}</div>
            </button>
          );
        })}
      </div>
      <Dialog
        open={!!preview}
        onClose={() => setPreview(null)}
        title={preview ? `${fmtTime(preview.pts)}${preview.wall_time ? ` · ${preview.wall_time.replace("T", " ").slice(0, 19)}` : ""}` : ""}
      >
        {preview && (
          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <div className="mb-1 font-mono text-[11px] uppercase tracking-wide text-muted">{t("fullCropLabel")}</div>
              <AuthImg path={preview.url} className="max-h-96 w-full rounded-control border border-line object-contain bg-black" />
            </div>
            {preview.upper_url && (
              <div>
                <div className="mb-1 font-mono text-[11px] uppercase tracking-wide text-muted">{t("upperCropLabel")}</div>
                <AuthImg path={preview.upper_url} className="max-h-96 w-full rounded-control border border-line object-contain bg-black" />
              </div>
            )}
          </div>
        )}
      </Dialog>
    </>
  );
}
