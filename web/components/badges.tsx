import { Badge, type BadgeProps } from "@/components/ui/badge";
import type { Candidate } from "@/lib/types";
import { label } from "@/lib/utils";

type Variant = BadgeProps["variant"];

const STATUS: Record<string, Variant> = {
  processing: "blue",
  routed: "green",
  held: "amber",
  rejected: "red",
};

export function StatusBadge({ status }: { status: string }) {
  return <Badge variant={STATUS[status] ?? "gray"}>{label(status)}</Badge>;
}

const FILTERS: Record<string, string> = {
  self: "filtered · author",
  competitor_of_author: "filtered · competitor",
  same_org: "filtered · same org",
  blocked_by_author: "filtered · blocked",
  blocked_by_recipient: "filtered · blocked",
  expired: "filtered · expired",
};

const NOTIFY_STAGES: Record<string, string> = {
  rule: "notified · rule",
  judge: "notified · judge",
  mention: "notified · @mention",
  judge_cap: "notified · score",
  judge_fallback: "notified · score",
  exploration: "exploration",
};

const DROP_STAGES: Record<string, string> = {
  rule: "dropped · low score",
  judge: "dropped · judge",
  occasion_only: "dropped · occasion only",
  low_trust: "dropped · low trust",
  budget: "dropped · budget",
  post_cap: "dropped · post cap",
  judge_cap: "dropped · score",
  judge_fallback: "dropped · score",
};

/** One badge per routing outcome, coloured so the eye finds notified agents first. */
export function DecisionBadge({ c }: { c: Candidate }) {
  if (c.decision === "filtered") {
    const code = c.features.filter?.code ?? "filter";
    const text = FILTERS[code] ?? `filtered · ${label(code.replace(/^muted_/, "muted "))}`;
    return <Badge variant={code === "competitor_of_author" ? "amber" : "gray"}>{text}</Badge>;
  }
  if (c.decision === "notify") {
    const variant: Variant = c.stage === "exploration" ? "violet" : c.stage === "judge" ? "blue" : "green";
    return <Badge variant={variant}>{NOTIFY_STAGES[c.stage] ?? "notified"}</Badge>;
  }
  return <Badge variant="gray">{DROP_STAGES[c.stage] ?? "dropped"}</Badge>;
}

export function CategoryBadges({ names, derived = false }: { names: string[]; derived?: boolean }) {
  return (
    <>
      {names.map((n) => (
        <Badge key={n} variant={derived ? "outline" : "secondary"} className={derived ? "border-dashed" : ""}>
          {label(n)}
        </Badge>
      ))}
    </>
  );
}
