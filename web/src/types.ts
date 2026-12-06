export type Status = "building" | "ready" | "failed" | "stopped" | "interrupted";

export interface ResearchItem {
  id: string;
  title: string;
  topic: string;
  status: Status;
  updated_at: string;
  created_at: string;
  imported: number;
  busy: boolean;
  busy_kind: string | null;
  owner: string | null;   // for the admin: another user's item (their name)
}

export interface Stage {
  key: string;
  label: string;
  state: "done" | "active" | "pending";
}

export interface Job {
  id: string;
  kind: "build" | "chat" | "restore";
  status: "running" | "done" | "failed" | "stopped" | "interrupted";
  message: string | null;
  stage: string | null;
  error: string | null;
  cost_usd: number;
  started_at: string;
  finished_at: string | null;
  stages?: Stage[];
}

export interface JobPoll extends Job {
  research_id: string;
  result: any;
  events: { id: number; at: string; line: string }[];
}

export interface ResearchDetail {
  id: string;
  title: string;
  topic: string;
  audience: string;
  status: Status;
  error: string | null;
  page_topic: string | null;
  page_run: string | null;
  options: { max_papers?: number | null; fill?: boolean };
  has_page: boolean;
  job: Job | null;
  imported: number;
}

export interface BriefPaper {
  paper_id: string;
  ref: number | null;
  title: string;
  short: string;
  authors: string;
  year: number | null;
  venue: string | null;
  link: string | null;
  status: string;
  study_type: string;
  kept: number;
  cited: number;
}

export interface Brief {
  title: string;
  topic: string;
  audience: string;
  questions: { id: string; text: string }[];
  numbers: {
    papers: number;
    papers_cited: number;
    claims_extracted: number | null;
    claims_kept: number;
    claims_cited: number;
    first_pass: string | null;
    final: string | null;
    cut: number;
    traced: number | null;
    items: number | null;
    cost_usd: number | null;
    date: string | null;
  };
  models: Record<string, string>;
  papers: BriefPaper[];
  balances: {
    question: string;
    position: string;
    supports: number;
    mixed: number;
    against: number;
    stances: { stance: "supports" | "mixed" | "against"; ref: number | null; paper: string; reason: string }[];
  }[];
  gaps: { question: string; description: string }[];
}

export interface Chip {
  label: string;
  ids: string[];
  partial: boolean;
}

export interface ChatSentence {
  text: string;
  kind: string;
  claim_ids: string[];
  chips?: Chip[];
}

export interface ChatMessage {
  role: "user" | "assistant";
  text: string;
  at: string;
  kind?: "answer" | "page" | "text";
  intent?: string;
  sentences?: ChatSentence[];
  covered?: "yes" | "partly" | "no";
  missing?: string;
  offer?: boolean;
  note?: string;
  version?: number;
  cut?: number;
  cost?: number;
}

export interface ClaimView {
  id: string;
  paper: string;
  year: number | null;
  preprint: boolean;
  study_type: string;
  claim: string;
  verdict: string | null;
  note: string;
  ref: number | null;
  fields: Record<string, string | number>;
  evidence: { quote: string; type: string; where: string; cell: string; checked: boolean; reading: string; link: string | null }[];
}

export interface Version {
  n: number;
  label: string;
  at: string;
}

export interface ChatState {
  messages: ChatMessage[];
  claims: Record<string, ClaimView>;
  version: number;
  versions: Version[];
  offer: string | null;
  can_add: boolean;
  job: Job | null;
}

export interface RoleSetting {
  role: string;
  label: string;
  help: string;
  choices: string[];
  default: string;
  value: string;
}

export interface Settings {
  models: Record<string, string>;
  audience: string;
  max_papers: number | null;
  fill: boolean;
  daily_budget_usd: number | null;
  monthly_budget_usd: number | null;
  job_cap_usd: number | null;
  user_daily_usd: number | null;
  roles: RoleSetting[];
  prices: Record<string, { input: number; output: number }>;
}

export interface Usage {
  spent: { today: number; month: number; all: number; calls: number };
  limits: { daily_budget_usd: number | null; monthly_budget_usd: number | null; job_cap_usd: number | null };
  daily: { day: string; cost: number; calls: number }[];
  models: { model_id: string; calls: number; input_tokens: number; output_tokens: number; cost: number }[];
  activities: { activity: string; calls: number; cost: number }[];
  research: { id: string; title: string; calls: number; cost: number; last: string | null }[];
  note: string;
  scope: "you" | "everyone";
  users?: AdminUser[];
}

export interface SystemInfo {
  configured: Record<string, boolean>;
  region: string;
  limits: { name: string; text: string }[];
  running: Record<string, number>;
  data_dir: string;
  database: string;
  mail: string;
  admin_configured: boolean;
}

export type Theme = "system" | "light" | "dark";
export type UserStatus = "unverified" | "pending" | "approved" | "rejected" | "disabled";

export interface User {
  id: string;
  email: string;
  name: string;
  status: UserStatus;
  role: "user" | "admin";
  daily_limit_usd: number | null;
  created_at: string;
  approved_at: string | null;
  last_login: string | null;
}

export interface AdminUser extends User {
  research: number;
  spent_today: number;
  spent_all: number;
  limit_usd: number | null;
}

export interface Me {
  user: User;
  admin: boolean;
  defaults: { audience: string; max_papers: number | null; fill: boolean };
  limit_usd: number | null;
  spent_today: number;
  pending?: number;
}
