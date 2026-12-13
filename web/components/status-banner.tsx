"use client";

import { useEffect, useState } from "react";
import useSWR from "swr";
import { CloudOff, Loader2 } from "lucide-react";
import { checkHealth, fetcher } from "@/lib/api";
import type { DemoStatus } from "@/lib/types";

const WAKE_AFTER_MS = 5000;
const RETRY_MS = 3000;

/**
 * Two banners under the header:
 * - "Waking up the server…" when /health hasn't answered within 5 s (Render's free tier sleeps
 *   after 15 min idle); it keeps retrying /health until the backend responds.
 * - "LLM quota reached: running in offline mode" when the backend switched to the mock LLM.
 */
export function StatusBanner() {
  const [up, setUp] = useState(false);
  const [slow, setSlow] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const slowTimer = setTimeout(() => !cancelled && setSlow(true), WAKE_AFTER_MS);
    (async () => {
      while (!cancelled) {
        if (await checkHealth()) {
          if (!cancelled) setUp(true);
          return;
        }
        await new Promise((r) => setTimeout(r, RETRY_MS));
      }
    })();
    return () => {
      cancelled = true;
      clearTimeout(slowTimer);
    };
  }, []);

  const { data: status } = useSWR<DemoStatus>(up ? "/demo/status" : null, fetcher, {
    refreshInterval: 30000,
  });

  if (!up && slow) {
    return (
      <div className="border-b bg-amber-50 text-amber-900">
        <div className="mx-auto flex max-w-5xl items-center gap-2 px-4 py-2 text-sm sm:px-6">
          <Loader2 className="h-4 w-4 animate-spin" />
          Waking up the server… The free backend sleeps when idle and can take about a minute to
          start.
        </div>
      </div>
    );
  }
  if (status?.llm.mode === "offline") {
    return (
      <div className="border-b bg-slate-100 text-slate-700">
        <div className="mx-auto flex max-w-5xl items-center gap-2 px-4 py-2 text-sm sm:px-6">
          <CloudOff className="h-4 w-4" />
          LLM quota reached: running in offline mode (deterministic mock LLM until{" "}
          {status.llm.until ? new Date(status.llm.until).toUTCString().slice(17, 22) + " UTC" : "tomorrow"}).
        </div>
      </div>
    );
  }
  return null;
}
