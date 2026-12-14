"use client";

import { useEffect, useState } from "react";
import useSWR from "swr";
import { CloudOff } from "lucide-react";
import { checkHealth, fetcher } from "@/lib/api";
import type { DemoStatus } from "@/lib/types";

const RETRY_MS = 3000;

/**
 * Banner under the header: "LLM quota reached: running in offline mode" when the backend
 * switched to the mock LLM. Waits for /health (retrying) before polling /demo/status.
 */
export function StatusBanner() {
  const [up, setUp] = useState(false);

  useEffect(() => {
    let cancelled = false;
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
    };
  }, []);

  const { data: status } = useSWR<DemoStatus>(up ? "/demo/status" : null, fetcher, {
    refreshInterval: 30000,
  });

  if (status?.llm.mode === "offline") {
    return (
      <div className="border-b bg-slate-100 text-slate-700">
        <div className="mx-auto flex max-w-5xl items-center gap-2 px-4 py-2 text-sm sm:px-6">
          <CloudOff className="h-4 w-4" />
          LLM quota reached: running in offline mode (deterministic mock LLM until{" "}
          {status.llm.until
            ? new Date(status.llm.until).toUTCString().slice(17, 22) + " UTC"
            : "tomorrow"}
          ).
        </div>
      </div>
    );
  }
  return null;
}
