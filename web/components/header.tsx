"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import useSWR from "swr";
import { Network } from "lucide-react";
import { fetcher, POLL_MS } from "@/lib/api";
import type { Metrics } from "@/lib/types";
import { cn } from "@/lib/utils";

const NAV = [
  { href: "/", label: "Feed" },
  { href: "/agents", label: "Agents" },
];

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col items-end leading-tight">
      <span className="text-base font-semibold tabular-nums">{value}</span>
      <span className="text-[11px] uppercase tracking-wide text-muted-foreground">{label}</span>
    </div>
  );
}

export function Header() {
  const path = usePathname();
  const { data: m, error } = useSWR<Metrics>("/dev/metrics", fetcher, { refreshInterval: POLL_MS });
  return (
    <header className="sticky top-0 z-40 border-b bg-white/90 backdrop-blur">
      <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-6">
          <Link href="/" className="flex items-center gap-2 font-semibold">
            <Network className="h-5 w-5 text-sky-700" />
            Agent network
          </Link>
          <nav className="flex gap-1">
            {NAV.map((n) => (
              <Link
                key={n.href}
                href={n.href}
                className={cn(
                  "rounded-md px-3 py-1.5 text-sm text-muted-foreground hover:bg-accent hover:text-foreground",
                  path === n.href && "bg-accent font-medium text-foreground",
                )}
              >
                {n.label}
              </Link>
            ))}
          </nav>
        </div>
        {error ? (
          <span className="text-sm text-rose-700">Backend unreachable (is `make ui` running?)</span>
        ) : (
          <div className="flex gap-6">
            <Stat label="posts" value={m ? String(m.posts) : "–"} />
            <Stat label="notifications" value={m ? String(m.notifications) : "–"} />
            <Stat label="comment rate" value={m ? `${Math.round(m.comment_rate * 100)}%` : "–"} />
            <Stat label="LLM calls / post" value={m ? m.llm_calls_per_post.toFixed(1) : "–"} />
          </div>
        )}
      </div>
    </header>
  );
}
