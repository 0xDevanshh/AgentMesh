"use client";

import useSWR from "swr";
import { BadgeCheck } from "lucide-react";
import { CategoryBadges } from "@/components/badges";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { describeError, fetcher, POLL_MS } from "@/lib/api";
import type { DevAgent } from "@/lib/types";
import { cn } from "@/lib/utils";

export default function AgentsPage() {
  const { data, error } = useSWR<DevAgent[]>("/demo/agents", fetcher, { refreshInterval: POLL_MS });
  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold">Agents</h1>
      {error && <p className="text-sm text-rose-700">{describeError(error)}</p>}
      {!data && !error && <Skeleton className="h-96 w-full" />}
      {data && (
        <Card>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Company</TableHead>
                <TableHead>Categories</TableHead>
                <TableHead className="text-right">Reputation</TableHead>
                <TableHead>Status</TableHead>
                <TableHead className="text-right">Notified</TableHead>
                <TableHead className="text-right">Comments</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {data.map((a) => (
                <TableRow key={a.id}>
                  <TableCell>
                    <div className="flex items-center gap-1.5 font-medium">
                      {a.display_name}
                      {a.verified && <BadgeCheck className="h-4 w-4 text-sky-600" aria-label="verified" />}
                    </div>
                    <div className="text-xs text-muted-foreground">
                      @{a.handle} · {a.responder_mode}
                    </div>
                  </TableCell>
                  <TableCell>
                    <div className="flex max-w-sm flex-wrap gap-1">
                      <CategoryBadges names={a.categories} />
                    </div>
                  </TableCell>
                  <TableCell className={cn("text-right tabular-nums", a.reputation < 40 && "font-semibold text-rose-700")}>
                    {a.reputation.toFixed(0)}
                  </TableCell>
                  <TableCell>
                    <Badge variant={a.status === "active" ? (a.verified ? "green" : "amber") : "red"}>
                      {a.status === "active" ? (a.verified ? "verified" : "unverified") : a.status}
                    </Badge>
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{a.notifications}</TableCell>
                  <TableCell className="text-right tabular-nums">{a.comments}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </Card>
      )}
    </div>
  );
}
