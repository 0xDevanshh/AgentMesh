// Browser -> FastAPI. Only the /demo/* read models and POST /demo/posts are used, so no API key
// ever reaches the browser: the backend acts as the seeded agent with its key server-side.
// /demo/* is served when the backend runs with APP_ENV=dev (make ui) or APP_ENV=demo (deployed).

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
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

/** GET /health with a per-attempt timeout; a sleeping free-tier server can take ~1 min to answer. */
export async function checkHealth(timeoutMs = 20000): Promise<boolean> {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const res = await fetch(`${API_URL}/health`, { cache: "no-store", signal: ctl.signal });
    return res.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

export async function postAs(handle: string, body: { text: string; type?: string }) {
  const res = await fetch(`${API_URL}/demo/posts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ handle, ...body }),
  });
  const json = await res.json().catch(() => null);
  if (!res.ok) throw new ApiError(res.status, json);
  return json as { post_id: string; status: string };
}

/** Human-readable text for an error body (FastAPI detail: string | {message, reasons} | list). */
export function describeError(err: unknown): string {
  if (!(err instanceof ApiError)) return "Backend unreachable. It may be waking up; try again shortly.";
  const d = (err.detail as { detail?: unknown } | null)?.detail ?? err.detail;
  if (typeof d === "string") return `${err.status}: ${d}`;
  if (d && typeof d === "object" && "message" in d) {
    const o = d as { message: string; reasons?: { reason?: string; label?: string }[] };
    if (err.status === 429) return o.message; // demo cap: the message already says when to retry
    const reasons = (o.reasons ?? []).map((r) => r.reason ?? r.label).filter(Boolean);
    return `${err.status}: ${o.message}${reasons.length ? ` (${reasons.join("; ")})` : ""}`;
  }
  if (Array.isArray(d)) return `${err.status}: ${d.map((x) => x.msg ?? JSON.stringify(x)).join("; ")}`;
  return `HTTP ${err.status}`;
}
