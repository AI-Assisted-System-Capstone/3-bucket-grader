export type Severity = {
  grade: string;
  grade_probabilities: Record<string, number>;
  bucket: string;
  bucket_probabilities: Record<string, number>;
  triage_score_raw: number;
  harm_probability_calibrated: number;
  priority_flag: boolean;
  model_version: string;
  fixture: boolean;
  // Words that moved this report's harm score up / down most.
  harm_words?: WordEffect[];
  safe_words?: WordEffect[];
  explainer?: string | null;
};
export type WordEffect = { term: string; effect: number };
export type EventType = {
  event_type_code: string;
  event_type_label: string;
  confidence: number;
  probabilities: Record<string, number>;
  model_version: string;
  fixture: boolean;
};
export type Match = {
  event_id: string;
  source_event_id?: string | null;
  similarity: number;
  event_date: string;
  location_name: string;
  encounter_service?: string;
  snippet?: string;
  reasons?: string[];
  shared_terms?: string[];
  grade?: string | null;
  harm_probability?: number | null;
  event_type_label?: string;
};
export type Facts = { medications: string[]; contributing_factors: string[] };
export type FilterOptions = {
  locations: string[];
  services: string[];
  date_min: string | null;
  date_max: string | null;
};
export type ThemeTrendRow = {
  theme_id: string;
  name: string;
  counts: number[];
  total: number;
  spikes: number[];
  area?: string;
  example?: string | null;
};
export type AreaTrendRow = {
  area: string;
  counts: number[];
  total: number;
  spikes: number[];
  theme_count: number;
};
export type CellReport = {
  id: string;
  event_id: string;
  event_date: string;
  location_name: string;
  encounter_service: string;
  grade?: string | null;
  harm_probability?: number | null;
  priority: boolean;
  snippet: string;
};
export type ThemeTrends = {
  period: "week" | "month";
  periods: string[];
  overall: number[];
  themes: ThemeTrendRow[];
  report_count: number;
  unthemed?: number[];
  areas?: AreaTrendRow[];
};
export type MedicationRow = {
  medication: string;
  count: number;
  harm_count: number;
  share: number;
  overall_share: number;
  ratio: number;
  unusual: boolean;
};
export type MedicationTable = {
  group: "location" | "service";
  medication_report_count: number;
  departments: { name: string; report_count: number; medications: MedicationRow[] }[];
  overall: { medication: string; count: number }[];
  rule: string;
};
export type Membership = {
  theme_id: string;
  label: string;
  membership_score: number;
};
export type Trend = {
  theme_id: string;
  current_count: number;
  baseline_count: number;
  percent_change: number | null;
  trend_score: number;
  status: "stable" | "watch" | "emerging";
  timeline: { week: string; count: number }[];
  period_start: string;
  period_end: string;
  as_of: string;
};
export type AI = {
  event_id: string;
  safety_flags?: string[];
  severity: Severity | null;
  event_type: EventType | null;
  themes: Membership[];
  similar_events: Match[];
  // null until there are enough earlier reports to judge.
  novelty?: {
    novel: boolean;
    nearest_similarity: number;
    threshold: number;
  } | null;
  trend_context: Trend[];
  errors: Record<string, string>;
  status: string;
  created_at: string;
  model_versions: Record<string, string>;
};
export type Decision = {
  id: string;
  grade: string;
  event_type_code: string;
  note: string;
  created_at: string;
  reviewer_name?: string;
};
export type Event = {
  batch_tier?: BatchTier | null;
  review_status?: "reviewed" | "unreviewed";
  id: string;
  event_id: string;
  event_comments: string;
  event_date: string;
  event_time?: string | null;
  date_received?: string | null;
  location_code?: string;
  location_name: string;
  encounter_service: string;
  facility: string;
  age_at_encounter: number | null;
  prescribed_medication: string;
  prescribed_dose: string;
  administered_medication: string;
  administered_dose: string;
  suspect_medication: string;
  suspect_dose: string;
  ai?: AI;
  analyst_decisions?: Decision[];
  facts?: Facts | null;
};
export type BatchTier = "immediate" | "secondary" | "routine" | "unscored";
export type Batch = {
  id: string;
  uploaded_at: string;
  status: "processing" | "complete" | "failed" | "interrupted";
  report_count: number;
  new_count: number;
  counts: Partial<Record<BatchTier, number>>;
  fixture_mode: boolean;
  analyzed_count?: number | null;
};
export type Pattern = {
  renamed?: boolean;
  area?: string | null;
  example?: string | null;
  trend_stale?: boolean;
  theme_id: string;
  name: string;
  keywords: string[];
  event_count: number;
  first_seen: string;
  last_seen: string;
  representative_event_ids: string[];
  location_distribution: Record<string, number>;
  facility_distribution: Record<string, number>;
  event_type_distribution: Record<string, number>;
  severity_distribution: Record<string, number>;
  trend: Trend | null;
};
export type Health = {
  fixture_mode: boolean;
  models: Record<string, string>;
  errors: Record<string, string>;
  rebuild: { status: string; error?: string };
  regrouped_at?: string | null;
  demo_notice?: string;
};

export type DashboardData = {
  generated_at: string;
  fixture_mode: boolean;
  event_count: number;
  unreviewed_count: number;
  reviewed_count: number;
  priority_unreviewed_count: number;
  analysis_issue_count: number;
  pending_analysis_count: number;
  emerging_pattern_count: number;
  novel_count?: number;
  safety_flag_count?: number;
  review_queue: DashboardReport[];
  recent_events: DashboardReport[];
  patterns: Pattern[];
};

export type DashboardReport = Pick<
  Event,
  "id" | "event_id" | "event_date" | "location_name" | "review_status"
> & {
  batch_tier?: string | null;
  ai?: {
    status: string;
    severity?: (Pick<Severity, "priority_flag" | "fixture"> & { grade?: string }) | null;
    safety_flags?: string[];
  } | null;
};
