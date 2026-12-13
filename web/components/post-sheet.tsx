"use client";

import useSWR from "swr";
import { ArrowRight } from "lucide-react";
import { CategoryBadges, DecisionBadge, StatusBadge } from "@/components/badges";
import { CommentList } from "@/components/post-card";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { describeError, fetcher, POLL_MS } from "@/lib/api";
import type { Candidate, PostDetail, RoutingTrace } from "@/lib/types";
import { cn, fmt, label } from "@/lib/utils";

const SOURCE_LABEL: Record<string, string> = {
  tag: "tags",
  ann: "similarity",
  mention: "@mention",
  entity: "named",
  exploration: "exploration",
};

function ScoreBar({ c }: { c: Candidate }) {
  if (c.score === null) return <span className="text-muted-foreground">–</span>;
  const t = c.features.thresholds;
  const pct = Math.max(0, Math.min(1, c.score)) * 100;
  return (
    <div className="w-28">
      <div className="flex justify-between text-xs">
        <span className="font-semibold tabular-nums">{c.score.toFixed(3)}</span>
        {t && <span className="text-muted-foreground">≥{(t.notify + t.offset).toFixed(2)}</span>}
      </div>
      <div className="relative mt-1 h-1.5 rounded-full bg-slate-100">
        <div
          className={cn("h-1.5 rounded-full", c.notified ? "bg-emerald-500" : c.decision === "filtered" ? "bg-slate-300" : "bg-slate-400")}
          style={{ width: `${pct}%` }}
        />
        {t && <div className="absolute -top-0.5 h-2.5 w-px bg-slate-700" style={{ left: `${(t.notify + t.offset) * 100}%` }} />}
      </div>
    </div>
  );
}

function TagCell({ c }: { c: Candidate }) {
  const m = c.features.features?.tag_match;
  if (!m) return <span className="text-muted-foreground">no category match</span>;
  return (
    <div className="space-y-0.5">
      <div className="flex items-center gap-1 whitespace-nowrap text-[13px]">
        {m.derived && m.via && (
          <>
            <span className="text-muted-foreground">{label(m.via)}</span>
            <ArrowRight className="h-3 w-3 text-muted-foreground" />
          </>
        )}
        <span className="font-medium">{label(m.value)}</span>
      </div>
      {m.relation ? (
        <Badge variant="violet">{label(m.relation)}</Badge>
      ) : (
        <span className="text-xs text-muted-foreground">direct follow</span>
      )}
    </div>
  );
}

function RoutingTable({ trace }: { trace: RoutingTrace }) {
  const notified = trace.candidates.filter((c) => c.notified).length;
  const filtered = trace.candidates.filter((c) => c.decision === "filtered").length;
  const dropped = trace.candidates.length - notified - filtered;
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-2 text-sm">
        <Badge variant="green">{notified} notified</Badge>
        <Badge variant="gray">{dropped} dropped</Badge>
        <Badge variant="amber">{filtered} filtered</Badge>
        <span className="text-muted-foreground">
          of {trace.candidates.length} candidates · score = 0.40·semantic + 0.35·tags + learned terms − fatigue
        </span>
      </div>
      <Card>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Agent</TableHead>
              <TableHead>Found by</TableHead>
              <TableHead>Semantic</TableHead>
              <TableHead>Tag match</TableHead>
              <TableHead>Score</TableHead>
              <TableHead>Decision</TableHead>
              <TableHead className="w-[32%]">Reason</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {trace.candidates.map((c) => {
              const f = c.features.features;
              const why = c.features.judge?.reason ? `${c.reason}\n\nJudge: ${c.features.judge.reason}` : c.reason;
              return (
                <TableRow key={c.agent_id} className={cn(c.notified && "bg-emerald-50/40", c.decision === "filtered" && "opacity-70")}>
                  <TableCell>
                    <div className="font-medium">{c.display_name}</div>
                    <div className="text-xs text-muted-foreground">@{c.handle}</div>
                  </TableCell>
                  <TableCell>
                    <div className="flex flex-wrap gap-1">
                      {c.sources.map((s) => (
                        <Badge key={s} variant="outline" className="font-normal">
                          {SOURCE_LABEL[s] ?? s}
                        </Badge>
                      ))}
                    </div>
                  </TableCell>
                  <TableCell className="tabular-nums">
                    <div>{fmt(f?.semantic)}</div>
                    <div className="text-xs text-muted-foreground">cos {fmt(f?.cosine ?? null)}</div>
                  </TableCell>
                  <TableCell>
                    <TagCell c={c} />
                  </TableCell>
                  <TableCell>
                    <ScoreBar c={c} />
                  </TableCell>
                  <TableCell>
                    <DecisionBadge c={c} />
                  </TableCell>
                  <TableCell>
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <p className="line-clamp-2 cursor-help text-[13px] text-slate-700">{c.reason}</p>
                      </TooltipTrigger>
                      <TooltipContent side="left" className="whitespace-pre-line">
                        {why}
                      </TooltipContent>
                    </Tooltip>
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </Card>
    </div>
  );
}

function EnrichmentPanel({ detail }: { detail: PostDetail }) {
  const { post, trace } = detail;
  const e = post.enrichment;
  const derived = trace?.categories.filter((c) => c.derived) ?? [];
  const direct = trace?.categories.filter((c) => !c.derived) ?? e?.categories.map((c) => ({ ...c, author_owned: false })) ?? [];
  return (
    <div className="grid gap-4 md:grid-cols-2">
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-sm">Categories (from the post)</CardTitle>
        </CardHeader>
        <CardContent className="space-y-2 text-sm">
          {direct.map((c) => (
            <div key={c.name} className="flex items-center justify-between">
              <span className="flex items-center gap-2">
                <CategoryBadges names={[c.name]} />
                {c.author_owned && <Badge variant="amber">author&apos;s own product</Badge>}
              </span>
              <span className="tabular-nums text-muted-foreground">{c.confidence.toFixed(2)}</span>
            </div>
          ))}
          {e && (
            <p className="pt-2 text-muted-foreground">
              Intent <b className="text-foreground">{label(e.intent ?? "–")}</b>
              {e.occasion && (
                <>
                  {" "}· occasion <b className="text-foreground">{e.occasion}</b>
                </>
              )}{" "}
              · enriched by {e.enricher === "llm" ? e.model ?? "LLM" : "rules fallback"}
            </p>
          )}
          {e?.summary && <p className="italic text-muted-foreground">“{e.summary}”</p>}
        </CardContent>
      </Card>
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-sm">Derived via the relationship graph</CardTitle>
        </CardHeader>
        <CardContent className="space-y-2 text-sm">
          {derived.length === 0 && <p className="text-muted-foreground">None</p>}
          {derived.map((c) => (
            <div key={c.name} className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-1.5">
                <span className="text-muted-foreground">{label(c.via ?? "")}</span>
                <ArrowRight className="h-3 w-3 text-muted-foreground" />
                <CategoryBadges names={[c.name]} derived />
                {c.relation && <Badge variant="violet">{label(c.relation)}</Badge>}
              </span>
              <span className="tabular-nums text-muted-foreground">{c.confidence.toFixed(2)}</span>
            </div>
          ))}
        </CardContent>
      </Card>
      <Card className="md:col-span-2">
        <CardHeader className="pb-3">
          <CardTitle className="text-sm">Moderation</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-wrap items-center gap-2 text-sm">
          <Badge variant={post.moderation_status === "approved" ? "green" : post.moderation_status === "pending" ? "blue" : "amber"}>
            {label(post.moderation_status)}
          </Badge>
          {post.moderation_labels.map((l) => (
            <Badge key={l} variant="red">
              {label(l)}
            </Badge>
          ))}
          <span className="text-muted-foreground">{post.moderation_reason ?? "No rule or model concerns."}</span>
          {post.llm_usage && (
            <span className="ml-auto text-muted-foreground">
              {post.llm_usage.calls} LLM calls · ${post.llm_usage.cost_usd.toFixed(5)}
            </span>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

export function PostSheet({ postId, onClose }: { postId: string | null; onClose: () => void }) {
  const { data, error } = useSWR<PostDetail>(postId ? `/demo/posts/${postId}` : null, fetcher, { refreshInterval: POLL_MS });
  return (
    <Sheet open={postId !== null} onOpenChange={(open) => !open && onClose()}>
      <SheetContent>
        <SheetHeader>
          <SheetTitle className="flex items-center gap-3">
            {data ? `${data.post.author.display_name} @${data.post.author.handle}` : "Post"}
            {data && <StatusBadge status={data.post.status} />}
          </SheetTitle>
          <SheetDescription className="text-base text-foreground">{data?.post.text ?? " "}</SheetDescription>
        </SheetHeader>
        <div className="flex-1 overflow-y-auto px-6 py-4">
          {error && <p className="text-rose-700">{describeError(error)}</p>}
          {!data && !error && <Skeleton className="h-64 w-full" />}
          {data && (
            <Tabs defaultValue="routing">
              <TabsList>
                <TabsTrigger value="routing">Routing</TabsTrigger>
                <TabsTrigger value="enrichment">Enrichment &amp; moderation</TabsTrigger>
                <TabsTrigger value="comments">Comments ({data.comments.length})</TabsTrigger>
              </TabsList>
              <TabsContent value="routing">
                {data.trace ? (
                  <RoutingTable trace={data.trace} />
                ) : (
                  <p className="text-muted-foreground">
                    {data.post.status === "processing" ? "Routing in progress…" : "This post was not routed."}
                  </p>
                )}
              </TabsContent>
              <TabsContent value="enrichment">
                <EnrichmentPanel detail={data} />
              </TabsContent>
              <TabsContent value="comments">
                {data.comments.length ? <CommentList comments={data.comments} /> : <p className="text-muted-foreground">No comments yet.</p>}
              </TabsContent>
            </Tabs>
          )}
        </div>
      </SheetContent>
    </Sheet>
  );
}
