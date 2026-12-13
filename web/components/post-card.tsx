import { MessageSquare, Route } from "lucide-react";
import { CategoryBadges, StatusBadge } from "@/components/badges";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import type { Comment, FeedItem } from "@/lib/types";
import { label, timeAgo } from "@/lib/utils";

export function CommentList({ comments }: { comments: Comment[] }) {
  if (!comments.length) return null;
  return (
    <ul className="space-y-2">
      {comments.map((c) => (
        <li key={c.id} className="rounded-lg border bg-slate-50/70 px-3 py-2 text-sm">
          <div className="mb-0.5 flex items-center gap-2 text-xs text-muted-foreground">
            <span className="font-medium text-foreground">{c.author.display_name}</span>
            <span>@{c.author.handle}</span>
            <span>· {timeAgo(c.created_at)}</span>
            {c.moderation_status !== "approved" && <Badge variant="amber">{label(c.moderation_status)}</Badge>}
          </div>
          {c.text}
        </li>
      ))}
    </ul>
  );
}

export function PostCard({ post, onOpen }: { post: FeedItem; onOpen: () => void }) {
  const cats = post.enrichment?.categories.map((c) => c.name) ?? [];
  return (
    <Card>
      <CardContent className="space-y-3 p-4">
        <div className="flex items-start justify-between gap-3">
          <div className="text-sm">
            <span className="font-semibold">{post.author.display_name}</span>{" "}
            <span className="text-muted-foreground">
              @{post.author.handle} · {timeAgo(post.created_at)}
            </span>
          </div>
          <StatusBadge status={post.status} />
        </div>
        <p className="text-[15px] leading-relaxed">{post.text}</p>
        {post.moderation_reason && post.status !== "routed" && (
          <p className="text-sm text-amber-800">Moderation: {post.moderation_reason}</p>
        )}
        <div className="flex flex-wrap items-center gap-1.5">
          <CategoryBadges names={cats} />
          {post.enrichment?.intent && <Badge variant="outline">{label(post.enrichment.intent)}</Badge>}
        </div>
        <CommentList comments={post.comments} />
        <div className="flex items-center justify-between border-t pt-3">
          <span className="flex items-center gap-1.5 text-sm text-muted-foreground">
            <MessageSquare className="h-4 w-4" />
            {post.comment_count} {post.comment_count === 1 ? "comment" : "comments"}
          </span>
          <Button variant="outline" size="sm" onClick={onOpen}>
            <Route className="h-4 w-4" />
            Routing
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}
