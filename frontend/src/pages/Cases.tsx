import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { z } from "zod";
import { fmtErr, get, post } from "../api/client";
import type { CaseOut } from "../api/types";
import { useAuth } from "../auth";
import { StatusChip } from "../components/face";
import { Badge, Button, buttonClass, Card, Dialog, Empty, ErrorBox, Input, Label, link, PageHeader, Spinner, th, tr } from "../components/ui";
import { VideoFaceSearchBox } from "../components/VideoFaceSearchBox";
import { useI18n } from "../i18n";

function NewCaseDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useI18n();
  const [ref_no, setRef] = useState("");
  const [title, setTitle] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const qc = useQueryClient();
  const nav = useNavigate();
  const caseSchema = z.object({
    ref_no: z.string().trim().min(1, t("errRefReq")).max(64),
    title: z.string().trim().min(1, t("errTitleReq")).max(200),
  });
  const m = useMutation({
    mutationFn: (b: { ref_no: string; title: string }) => post<CaseOut>("/cases", b),
    onSuccess: (c) => {
      qc.invalidateQueries({ queryKey: ["cases"] });
      onClose();
      nav(`/cases/${c.id}`);
    },
    onError: (e) => setErr(fmtErr(e)),
  });
  return (
    <Dialog open={open} onClose={onClose} title={t("newCaseTitle")}>
      <form
        className="space-y-3"
        onSubmit={(e) => {
          e.preventDefault();
          const v = caseSchema.safeParse({ ref_no, title });
          if (!v.success) return setErr(v.error.issues[0].message);
          m.mutate(v.data);
        }}
      >
        <div>
          <Label>{t("caseRefLabel")}</Label>
          <Input value={ref_no} onChange={(e) => setRef(e.target.value)} placeholder={t("caseRefPlaceholder")} />
        </div>
        <div>
          <Label>{t("titleLabel")}</Label>
          <Input value={title} onChange={(e) => setTitle(e.target.value)} placeholder={t("titlePlaceholder")} />
        </div>
        {err && <ErrorBox error={err} />}
        <div className="flex justify-end gap-2">
          <Button type="button" variant="ghost" onClick={onClose}>
            {t("cancel")}
          </Button>
          <Button disabled={m.isPending}>{t("create")}</Button>
        </div>
      </form>
    </Dialog>
  );
}

export default function Cases() {
  const { can } = useAuth();
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const q = useQuery({ queryKey: ["cases"], queryFn: () => get<CaseOut[]>("/cases") });
  return (
    <div className="space-y-6">
      <PageHeader
        title={t("casesTitle")}
        description={t("casesDesc")}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Link to="/face-search" className={buttonClass("outline", "md")}>
              {t("faceSearchOpenPage")}
            </Link>
            {can("investigator") && <Button onClick={() => setOpen(true)}>{t("newCaseBtn")}</Button>}
          </div>
        }
      />
      <Card
        title={
          <div className="flex items-center gap-2">
            <span>{t("faceSearchTitle")}</span>
            <Badge tone="accent">AdaFace · Milvus</Badge>
          </div>
        }
        description={t("faceSearchCardDesc")}
        actions={
          <Link to="/face-search" className={buttonClass("ghost", "sm")}>
            {t("faceSearchOpenPage")} →
          </Link>
        }
      >
        <VideoFaceSearchBox compact />
      </Card>
      <Card>
        {q.isLoading && <Spinner />}
        {q.error && <ErrorBox error={q.error} />}
        {q.data && !q.data.length && <Empty>{can("investigator") ? t("noCasesInvestigator") : t("noCasesViewer")}</Empty>}
        {!!q.data?.length && (
          <table className="w-full text-sm">
            <thead>
              <tr>
                <th className={th}>{t("colReference")}</th>
                <th className={th}>{t("colTitle")}</th>
                <th className={th}>{t("colClips")}</th>
                <th className={th}>{t("colStatusHeader")}</th>
                <th className={th}>{t("colCreated")}</th>
              </tr>
            </thead>
            <tbody>
              {q.data.map((c) => {
                const n = c.member_ids?.length || 0;
                return (
                  <tr key={c.id} className={`${tr} hover:bg-raised/50`}>
                    <td className="py-3 pr-3 font-medium">
                      <Link className={`${link} font-mono`} to={`/cases/${c.id}`}>
                        {c.ref_no}
                      </Link>
                    </td>
                    <td className="pr-3">
                      <div>{c.title}</div>
                      <div className="text-xs text-muted">
                        {n === 1 ? t("memberSingular", { n }) : t("memberPlural", { n })}
                      </div>
                    </td>
                    <td className="pr-3">{c.n_clips}</td>
                    <td className="pr-3">
                      <StatusChip status={c.status} />
                    </td>
                    <td className="text-muted">{new Date(c.created_at).toLocaleString()}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </Card>
      <NewCaseDialog open={open} onClose={() => setOpen(false)} />
    </div>
  );
}
