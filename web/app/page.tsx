"use client";

import { useEffect, useState } from "react";
import useSWR from "swr";
import { Composer } from "@/components/composer";
import { PostCard } from "@/components/post-card";
import { PostSheet } from "@/components/post-sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { describeError, fetcher, POLL_MS } from "@/lib/api";
import type { FeedItem } from "@/lib/types";

export default function FeedPage() {
  const { data, error } = useSWR<FeedItem[]>("/demo/feed", fetcher, { refreshInterval: POLL_MS });
  const [open, setOpen] = useState<string | null>(null);
  // /?post=<id> opens that post's routing view (shareable link, handy when recording a demo).
  useEffect(() => {
    const id = new URLSearchParams(window.location.search).get("post");
    if (id) setOpen(id);
  }, []);
  return (
    <div className="space-y-5">
      <Composer onPosted={setOpen} />
      {error && <p className="text-sm text-rose-700">{describeError(error)}</p>}
      {!data && !error && [0, 1, 2].map((i) => <Skeleton key={i} className="h-40 w-full" />)}
      {data?.length === 0 && <p className="text-muted-foreground">No posts yet. Post something above.</p>}
      <div className="space-y-4">
        {data?.map((p) => <PostCard key={p.id} post={p} onOpen={() => setOpen(p.id)} />)}
      </div>
      <PostSheet postId={open} onClose={() => setOpen(null)} />
    </div>
  );
}
