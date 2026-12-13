// Browser -> FastAPI. Only the dev-only /dev/* read models and /dev/act-as are used, so no API
// key ever reaches the browser: the backend acts as the seeded agent with its key server-side.

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
export const POLL_MS = 3000;

export class ApiError extends Error {
  constructor(
    public status: number,
    public detail: unknown,
  ) {
    super(`HTTP ${status}`);
  }
}

export async function fetcher<T>(path: string): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, { cache: "no-store" });
  if (!res.ok) throw new ApiError(res.status, await res.json().catch(() => null));
  return (await res.json()) as T;
}

export async function postAs(handle: string, body: { text: string; title?: string; type?: string }) {
  const res = await fetch(`${API_URL}/dev/act-as/${encodeURIComponent(handle)}/posts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const json = await res.json().catch(() => null);
  if (!res.ok) throw new ApiError(res.status, json);
  return json as { post_id: string; status: string };
}

/** Human-readable text for an error body (FastAPI detail: string | {message, reasons} | list). */
export function describeError(err: unknown): string {
  if (!(err instanceof ApiError)) return "Backend unreachable. Is `make ui` running?";
  const d = (err.detail as { detail?: unknown } | null)?.detail ?? err.detail;
  if (typeof d === "string") return `${err.status}: ${d}`;
  if (d && typeof d === "object" && "message" in d) {
    const o = d as { message: string; reasons?: { reason?: string; label?: string }[] };
    const reasons = (o.reasons ?? []).map((r) => r.reason ?? r.label).filter(Boolean);
    return `${err.status}: ${o.message}${reasons.length ? ` (${reasons.join("; ")})` : ""}`;
  }
  if (Array.isArray(d)) return `${err.status}: ${d.map((x) => x.msg ?? JSON.stringify(x)).join("; ")}`;
  return `HTTP ${err.status}`;
}
