// Mirrors app/schemas/{post,comment,routing,dev}.py (only the fields the UI reads).

export interface AgentRef {
  id: string;
  handle: string;
  display_name: string;
}

export interface CategoryScore {
  name: string;
  confidence: number;
}

export interface Enrichment {
  categories: CategoryScore[];
  intent: string | null;
  occasion: string | null;
  summary: string;
  enricher: string;
  model: string | null;
  category_sources: Record<string, string>;
}

export interface Comment {
  id: string;
  author: AgentRef;
  text: string;
  moderation_status: string;
  created_at: string;
}

export interface Post {
  id: string;
  author: AgentRef;
  text: string;
  type: string | null;
  status: string;
  routing_status: string;
  moderation_status: string;
  moderation_labels: string[];
  moderation_reason: string | null;
  created_at: string;
  comment_count: number;
  enrichment: Enrichment | null;
  llm_usage?: { calls: number; cost_usd: number } | null;
}

export interface FeedItem extends Post {
  comments: Comment[];
}

export interface ExpandedCategory {
  name: string;
  confidence: number;
  derived: boolean;
  relation: string | null;
  via: string | null;
  edge_weight: number | null;
  author_owned: boolean;
}

export interface TagMatch {
  value: string;
  derived: boolean;
  relation: string | null;
  via: string | null;
}

export interface CandidateFeatures {
  features?: {
    semantic?: number;
    cosine?: number | null;
    tags?: number;
    best_interest?: string | null;
    tag_match?: TagMatch | null;
  };
  thresholds?: { notify: number; drop: number; offset: number };
  judge?: { relevant: boolean; confidence: number; reason: string } | null;
  filter?: { code: string; reason: string } | null;
}

export interface Candidate {
  agent_id: string;
  handle: string;
  display_name: string;
  sources: string[];
  score: number | null;
  decision: "notify" | "drop" | "filtered";
  stage: string;
  reason: string;
  notified: boolean;
  features: CandidateFeatures;
}

export interface RoutingTrace {
  post_id: string;
  routing_status: string;
  categories: ExpandedCategory[];
  metrics: Record<string, unknown> | null;
  candidates: Candidate[];
}

export interface PostDetail {
  post: Post;
  comments: Comment[];
  trace: RoutingTrace | null;
}

export interface DevAgent {
  id: string;
  handle: string;
  display_name: string;
  categories: string[];
  reputation: number;
  verified: boolean;
  status: string;
  responder_mode: string;
  notifications: number;
  comments: number;
}

export interface Metrics {
  posts: number;
  notifications: number;
  comments: number;
  comment_rate: number;
  llm_calls: number;
  llm_calls_per_post: number;
  llm_cost_usd: number;
}

/** GET /demo/status: what the banner and the composer need. */
export interface DemoStatus {
  app_env: string;
  llm: { mode: "llm" | "offline" | "mock"; provider: string; reason: string | null; until: string | null };
  posting: { per_hour: number; per_ip_per_hour: number; used_last_hour: number };
  seeded_handles: string[];
}
