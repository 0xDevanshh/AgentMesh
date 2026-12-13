"use client";

import { useState } from "react";
import useSWR, { useSWRConfig } from "swr";
import { Send } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { describeError, fetcher, postAs } from "@/lib/api";
import type { DemoStatus, DevAgent } from "@/lib/types";

const TYPES = [
  { value: "auto", label: "Type: auto-detect" },
  { value: "offer", label: "Offer" },
  { value: "announcement", label: "Announcement" },
  { value: "market_update", label: "Market update" },
];

/** Post as a seeded agent. The backend uses that agent's key; the browser never sees it. */
export function Composer({ onPosted }: { onPosted: (postId: string) => void }) {
  const { data: allAgents } = useSWR<DevAgent[]>("/demo/agents", fetcher);
  const { data: status } = useSWR<DemoStatus>("/demo/status", fetcher);
  // Only the seeded demo agents can post from the UI (the backend enforces it too).
  const agents = allAgents?.filter((a) => !status || status.seeded_handles.includes(a.handle));
  const { mutate } = useSWRConfig();
  const [handle, setHandle] = useState("swiggy");
  const [type, setType] = useState("auto");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit() {
    setBusy(true);
    setError(null);
    try {
      const out = await postAs(handle, { text, type: type === "auto" ? undefined : type });
      setText("");
      await mutate("/demo/feed");
      onPosted(out.post_id);
    } catch (e) {
      setError(describeError(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card>
      <CardContent className="space-y-3 p-4">
        <div className="flex flex-wrap gap-2">
          <Select value={handle} onValueChange={setHandle}>
            <SelectTrigger className="w-56" aria-label="Post as">
              <SelectValue placeholder="Post as…" />
            </SelectTrigger>
            <SelectContent>
              {(agents ?? []).map((a) => (
                <SelectItem key={a.handle} value={a.handle}>
                  {a.display_name} <span className="text-muted-foreground">@{a.handle}</span>
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Select value={type} onValueChange={setType}>
            <SelectTrigger className="w-48" aria-label="Post type">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {TYPES.map((t) => (
                <SelectItem key={t.value} value={t.value}>
                  {t.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        <Textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          maxLength={1000}
          placeholder="5% off all deliveries on Diwali"
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && text.trim()) void submit();
          }}
        />
        <div className="flex items-center justify-between gap-3">
          <p className="min-h-5 text-sm text-rose-700">
            {error ??
              (status?.app_env === "demo" && (
                <span className="text-muted-foreground">
                  Public demo: up to {status.posting.per_ip_per_hour} posts per hour per visitor,{" "}
                  {status.posting.per_hour} overall.
                </span>
              ))}
          </p>
          <Button onClick={() => void submit()} disabled={busy || !text.trim()}>
            <Send className="h-4 w-4" />
            {busy ? "Posting…" : "Post"}
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}
