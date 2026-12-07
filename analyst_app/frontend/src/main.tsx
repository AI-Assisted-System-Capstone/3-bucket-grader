import React, { useEffect, useRef, useState } from "react";
import {
  Link,
  NavLink,
  Route,
  Routes,
  useParams,
  useLocation,
  useNavigate,
  useSearchParams,
} from "react-router-dom";
import {
  Activity,
  CircleUserRound,
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  BarChart3,
  BookOpen,
  CheckCircle2,
  ChevronRight,
  ClipboardList,
  Layers3,
  LayoutDashboard,
  LockKeyhole,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  LoaderCircle,
  Pill,
  Upload,
  X,
} from "lucide-react";
import { drugName, properName, themeName } from "./format";
import type {
  AI,
  Batch,
  Event,
  FilterOptions,
  Health,
  Match,
  Pattern,
  Trend,
  WordEffect,
} from "./types";
import { Dashboard } from "./Dashboard";
import {
  EVENT_TYPES,
  GRADE_NAMES,
  HARM_GRADES,
  TIER_HELP,
  TIER_NAMES,
  TREND_WORDS,
  eventTypeName,
  gradeText,
} from "./labels";
import { MedicationsPage, RisingBriefing, ThemeTrendsPanel } from "./Insights";
import { GuidePage } from "./Guide";
import { ProfilePage, ReviewsPage, type Me } from "./Profile";
import { TourProvider } from "./Tour";
import "./styles.css";

// With sign-in on, a 401 means the session ended: sign in, then come back here.
export function signIn(): never {
  window.location.assign(
    "/auth/login?next=" + encodeURIComponent(window.location.pathname + window.location.search),
  );
  throw new Error("Signing in again…");
}
export async function api<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(
    "/api" + path,
    body === undefined
      ? undefined
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  if (response.status === 401) signIn();
  if (!response.ok) {
    // Only display approved, non-sensitive server messages, never echoed inputs.
    const messages: Record<number, string> = {
      404: "This item could not be found. Return to the list and refresh.",
      422: "Check the required fields and allowed values, then try again.",
      503: "The local embedding model is unavailable. Check model status before retrying.",
    };
    const conflict =
      path === "/events"
        ? "That source event ID already exists. Use a unique ID or open the existing report."
        : path.includes("/similar")
          ? "This report's embedding is not ready. Queue analysis, then refresh."
          : path.endsWith("/retry")
            ? "This batch is already running or complete. Refresh to check its progress."
            : "This operation is already queued. Refresh to check its progress.";
    throw new Error(
      response.status === 409
        ? conflict
        : messages[response.status] ||
          `Request failed (${response.status}). Please retry or check the local API.`,
    );
  }
  return response.json() as Promise<T>;
}
// The three harm groups, in words a reviewer can read at a glance.
export const BUCKET_NAMES: Record<string, string> = {
  none: "no harm (A–D)",
  some: "temporary harm (E–F)",
  serious: "serious harm (G–I)",
};

// keep: a reload of the same path (a poll or refresh) leaves the current data
// and error on screen until the new response arrives, instead of flashing a loader.
export function useLoad<T>(path: string, tick = 0, keep = false) {
  const [data, setData] = useState<T | null>(null),
    [error, setError] = useState("");
  const loaded = useRef("");
  useEffect(() => {
    let live = true;
    if (!keep || loaded.current !== path) {
      setData(null);
      setError("");
    }
    loaded.current = path;
    api<T>(path)
      .then((v) => {
        if (!live) return;
        setData(v);
        setError("");
      })
      .catch((e) => {
        if (live) setError(e.message);
      });
    return () => {
      live = false;
    };
  }, [path, tick]);
  return { data, error, loading: data === null && !error };
}
export function Loading({ text = "Loading…" }: { text?: string }) {
  return (
    <div className="loading" role="status">
      <LoaderCircle size={18} className="spin" />
      {text}
    </div>
  );
}
function RouteFocus() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
    document.getElementById("main-content")?.focus({ preventScroll: true });
  }, [pathname]);
  return null;
}
const patternOrder = (a: Pattern, b: Pattern) => {
  const rank = { emerging: 0, watch: 1, stable: 2 };
  return (
    (a.trend ? rank[a.trend.status] : 3) -
      (b.trend ? rank[b.trend.status] : 3) || b.event_count - a.event_count
  );
};
export const pct = (n: number) => `${(n * 100).toFixed(1)}%`;
// Percentages on tiny counts mislead (3 vs 0.4 is "+700%"), so small themes get words.
const change = (t: Trend) =>
  t.baseline_count < 1 || t.current_count < 5
    ? t.current_count > t.baseline_count
      ? "Up from usual"
      : t.current_count < t.baseline_count
        ? "Down from usual"
        : "Same as usual"
    : `${t.percent_change! >= 0 ? "+" : ""}${t.percent_change!.toFixed(0)}% compared with a usual week`;
export function ErrorNote({ text }: { text: string }) {
  return text ? (
    <div role="alert" className="error">
      {text}
    </div>
  ) : null;
}
export function Tag({
  children,
  kind = "neutral",
}: {
  children: React.ReactNode;
  kind?: string;
}) {
  return <span className={"tag " + kind}>{children}</span>;
}
export function Heading({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow?: string;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="heading">
      <div>
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </div>
  );
}
export function Empty({ text }: { text: string }) {
  return (
    <div className="empty">
      <Layers3 size={30} />
      <p>{text}</p>
    </div>
  );
}
function Spark({ trend, large = false }: { trend: Trend; large?: boolean }) {
  const max = Math.max(...trend.timeline.map((p) => p.count), 1);
  return (
    <div
      className={"spark " + (large ? "large" : "")}
      role="img"
      aria-label={`Weekly event counts: ${trend.timeline.map((p) => p.week + ": " + p.count).join(", ")}`}
    >
      {trend.timeline.map((p, i) => (
        <div className="bar-wrap" key={p.week}>
          <div
            title={`${p.week}: ${p.count}`}
            className={i === trend.timeline.length - 1 ? "bar current" : "bar"}
            style={{ height: `${Math.max((p.count / max) * 100, 3)}%` }}
          />
          {large && <small>{p.week.slice(5)}</small>}
        </div>
      ))}
    </div>
  );
}
// Top three locations with counts, then how many others.
function topLocations(counts: Record<string, number> = {}) {
  const sorted = Object.entries(counts).sort((x, y) => y[1] - x[1]);
  if (!sorted.length) return "No assigned locations";
  const shown = sorted.slice(0, 3).map(([name, n]) => `${name} (${n})`);
  const more = sorted.length - 3;
  return shown.join(" · ") + (more > 0 ? ` · +${more} more` : "");
}

// Share of the theme's reports whose suggested grade is E–I (harm).
function harmShare(grades: Record<string, number> = {}) {
  const scored = Object.entries(grades).filter(([g]) => g !== "unavailable");
  const total = scored.reduce((sum, [, n]) => sum + n, 0);
  if (!total) return "";
  const harmed = scored
    .filter(([g]) => ["E", "F", "G", "H", "I"].includes(g))
    .reduce((sum, [, n]) => sum + n, 0);
  return `AI suggests harm (grade E–I) for ${Math.round((harmed / total) * 100)}% of its ${total} reports`;
}

// The words that moved the harm score most. Tiny effects and bare numbers
// ("02", "00") are noise to a reader, so they are left out; strength is shown
// by weight, not by a number.
function WordList({ words }: { words: WordEffect[] }) {
  const shown = words.filter(
    (w) => Math.abs(w.effect) >= 0.005 && !/^[\d\s.:-]+$/.test(w.term),
  );
  if (!shown.length) return <p className="muted">No single word stood out.</p>;
  const top = Math.max(...shown.map((w) => Math.abs(w.effect)));
  return (
    <ul className="word-list">
      {shown.map((w) => (
        <li
          key={w.term}
          className={Math.abs(w.effect) >= top / 2 ? "strong" : ""}
          title={`Moved the harm score by ${(Math.abs(w.effect) * 100).toFixed(1)} points out of 100`}
        >
          <span>{w.term}</span>
        </li>
      ))}
    </ul>
  );
}

function PatternCard({ pattern }: { pattern: Pattern }) {
  const t = pattern.trend;
  return (
    <Link
      to={"/trends/" + pattern.theme_id}
      className={"pattern-card " + (t?.status || "")}
    >
      <div className="row">
        <span className="pattern-area">{pattern.area || "Theme"}</span>
        <Tag kind={t?.status}>
          {t ? TREND_WORDS[t.status] : "Not enough history"}
        </Tag>
      </div>
      <h3>{themeName(pattern.name)}</h3>
      {pattern.example && (
        <p className="pattern-example">e.g. “{pattern.example}”</p>
      )}
      <p>{topLocations(pattern.location_distribution)}</p>
      {harmShare(pattern.severity_distribution) && (
        <p className="muted">{harmShare(pattern.severity_distribution)}</p>
      )}
      {t && (
        <>
          <Spark trend={t} />
          <div className="pattern-stats">
            <span>
              <b>{t.current_count}</b>
              <small>Last full week</small>
            </span>
            <span>
              <b>{t.baseline_count.toFixed(1)}</b>
              <small>Usual per week</small>
            </span>
            <span className="growth">{change(t)}</span>
          </div>
        </>
      )}
      <div className="card-footer">
        Open theme <ArrowUpRight size={16} />
      </div>
    </Link>
  );
}

function EventTable({
  events,
  loading = false,
  error = "",
  batchId = "",
  batchProcessing = false,
}: {
  events: Event[];
  loading?: boolean;
  error?: string;
  batchId?: string;
  batchProcessing?: boolean;
}) {
  if (loading) return <Loading text="Loading reports…" />;
  if (error && !events.length) return null;
  return (
    <div
      className="table-wrap"
      role="region"
      data-tour="queue-list"
      aria-label="Safety reports table"
      tabIndex={0}
    >
      <table>
        <caption className="sr-only">
          Safety reports and AI suggestions. Open a report to record an analyst
          decision.
        </caption>
        <thead>
          <tr>
            <th>Report</th>
            <th>Date / location</th>
            <th>Priority</th>
            <th>AI suggestion</th>
            <th>Your review</th>
          </tr>
        </thead>
        <tbody>
          {events.map((e) => {
            const tier = e.batch_tier || "";
            const sev = e.ai?.severity;
            return (
              <tr key={e.id} className={tier === "immediate" ? "priority-row" : ""}>
                <td data-label="Report">
                  <Link
                    className="event-link"
                    to={
                      "/events/" +
                      e.id +
                      (batchId ? `?batch=${encodeURIComponent(batchId)}` : "")
                    }
                  >
                    {e.event_id}
                    <ChevronRight size={14} />
                  </Link>
                  <span className="truncate">{e.event_comments}</span>
                </td>
                <td data-label="Date / location">
                  {e.event_date}
                  <small>{e.location_name || "Location not supplied"}</small>
                </td>
                <td data-label="Priority">
                  <Tag kind={tier === "immediate" ? "watch" : undefined}>
                    <span title={TIER_HELP[tier] || ""}>
                      {tier === "immediate" && <AlertTriangle size={13} />}
                      {tier
                        ? TIER_NAMES[tier]
                        : batchProcessing || e.ai?.status === "pending"
                          ? "Grading…"
                          : "Not graded"}
                    </span>
                  </Tag>
                  {e.ai?.safety_flags?.map((f) => (
                    <small key={f} className="flag-reason">
                      {f}
                    </small>
                  ))}
                  {tier === "immediate" && !e.ai?.safety_flags?.length && (
                    <small>Harm score passed the review cutoff</small>
                  )}
                  {e.ai?.novelty?.novel && (
                    <Tag kind="watch">New kind of event</Tag>
                  )}
                </td>
                <td data-label="AI suggestion">
                  {sev ? (
                    <>
                      <b>Grade {gradeText(sev.grade)}</b>
                      <small>
                        Chance of harm {pct(sev.harm_probability_calibrated)}
                        {sev.fixture ? " · sample" : ""}
                      </small>
                      {e.ai?.event_type && (
                        <small>{e.ai.event_type.event_type_label}</small>
                      )}
                    </>
                  ) : (
                    <span className="muted">
                      {e.ai?.status === "failed" ? "AI could not finish" : "—"}
                    </span>
                  )}
                </td>
                <td data-label="Your review">
                  <span className="review-label">
                    {e.review_status === "reviewed" ? (
                      <>
                        <CheckCircle2 size={14} />
                        Reviewed
                        {e.analyst_decisions?.length ? (
                          <small>
                            You: grade{" "}
                            {e.analyst_decisions[e.analyst_decisions.length - 1].grade}
                          </small>
                        ) : null}
                      </>
                    ) : (
                      "Not yet"
                    )}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {!events.length && (
        <Empty text="No reports yet. Upload a MIDAS export to begin." />
      )}
    </div>
  );
}
function Worklist() {
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const batchId = params.get("batch") || "";
  const filters: Record<string, string> = {
    all: "All reports",
    priority: "Review first, not yet reviewed",
    unreviewed: "Not yet reviewed",
    novel: "New kinds of events",
    reviewed: "Reviewed",
    analysis_issues: "AI could not finish",
  };
  const filter = Object.hasOwn(filters, params.get("filter") || "")
    ? params.get("filter")!
    : "all";
  const page = Math.floor(
    Math.max(1, Math.min(1000000, Number(params.get("page")) || 1)),
  );
  const offset = (Math.floor(page) - 1) * 50;
  // Extra filters, kept in the address so Back and links keep them.
  const extra: Record<string, string> = {};
  for (const key of ["tier", "location", "service", "from", "to"]) {
    const v = params.get(key);
    if (v) extra[key] = v;
  }
  function setFilter(key: string, value: string) {
    const next: Record<string, string> = { filter, ...extra };
    if (value) next[key] = value;
    else delete next[key];
    setParams(next);
  }
  function paginate(next: number) {
    setParams(
      batchId
        ? { batch: batchId, page: String(next) }
        : { filter, ...extra, page: String(next) },
    );
  }
  const filterOptions = useLoad<FilterOptions>("/filters");
  const extraQuery = Object.entries({
    tier: extra.tier,
    location: extra.location,
    service: extra.service,
    date_from: extra.from,
    date_to: extra.to,
  })
    .filter(([, v]) => v)
    .map(([k, v]) => `&${k}=${encodeURIComponent(v!)}`)
    .join("");
  const [tick, setTick] = useState(0),
    [show, setShow] = useState(params.get("new") === "1"),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  const [showUpload, setShowUpload] = useState(params.get("upload") === "1"),
    [uploading, setUploading] = useState(false),
    [retrying, setRetrying] = useState(false);
  const history = useLoad<Batch[]>("/batches", tick, true);
  const events = useLoad<{ items: Event[]; total: number; batch?: Batch }>(
    batchId
      ? `/batches/${encodeURIComponent(batchId)}?offset=${offset}&limit=50`
      : `/events?offset=${offset}&limit=50&filter=${filter}${extraQuery}`,
    tick,
    true,
  );
  const batch = events.data?.batch;
  const processing = batch?.status === "processing";
  // Depends on tick, not on the response, so one failed poll does not stop polling.
  useEffect(() => {
    if (!processing) return;
    const timer = window.setTimeout(() => setTick((value) => value + 1), 1600);
    return () => window.clearTimeout(timer);
  }, [processing, tick]);

  async function upload(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (uploading) return;
    const input = e.currentTarget.elements.namedItem("workbook");
    const file =
      input instanceof HTMLInputElement ? input.files?.[0] : undefined;
    setError("");
    if (
      !(file instanceof File) ||
      !/\.xlsx$/i.test(file.name) ||
      !file.size ||
      file.size > 8 * 1024 * 1024
    ) {
      setError("Choose a non-empty Excel .xlsx export no larger than 8 MB.");
      return;
    }
    setUploading(true);
    try {
      const response = await fetch("/api/batches", {
        method: "POST",
        headers: {
          "Content-Type":
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        },
        body: file,
      });
      if (response.status === 401) signIn();
      if (!response.ok) {
        const body = [409, 413, 415, 422].includes(response.status)
          ? await response.json()
          : {};
        throw new Error(
          typeof body.detail === "string"
            ? body.detail
            : "Upload failed. Check the local app and try again.",
        );
      }
      const saved: Batch = await response.json();
      window.dispatchEvent(new Event("tour:uploaded"));
      setShowUpload(false);
      setParams({ batch: saved.id });
      setTick((value) => value + 1);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setUploading(false);
    }
  }

  async function retryBatch() {
    setRetrying(true);
    setError("");
    try {
      await api(`/batches/${encodeURIComponent(batchId)}/retry`, {});
      setTick((value) => value + 1);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setRetrying(false);
    }
  }
  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    setError("");
    const f = new FormData(e.currentTarget);
    try {
      const saved = await api<Event>("/events", Object.fromEntries(f));
      navigate("/events/" + saved.id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <Heading
        title="Review queue"
        description="Work from the top: open a report, read it, check the AI's suggestion and record your decision. Reports most likely to involve harm are listed first."
        action={
          <div className="row">
            <button
              disabled={uploading || busy}
              aria-expanded={showUpload}
              aria-controls="upload-export"
              onClick={() => {
                setShowUpload(!showUpload);
                setShow(false);
                setError("");
              }}
            >
              <Upload size={16} />
              {showUpload ? "Close upload" : "Upload MIDAS export"}
            </button>
            <button
              className="secondary"
              disabled={busy || uploading}
              aria-expanded={show}
              aria-controls="new-report"
              onClick={() => {
                setShow(!show);
                setShowUpload(false);
                setError("");
              }}
            >
              {show ? <X size={16} /> : <Plus size={16} />}
              {show ? "Close" : "Add one report"}
            </button>
          </div>
        }
      />
      <ErrorNote text={error || events.error} />
      {showUpload && (
        <form
          id="upload-export"
          data-tour="upload"
          className="panel form report-form"
          onSubmit={upload}
          aria-busy={uploading}
        >
          <h2>Upload a MIDAS export</h2>
          <p className="muted">
            Choose the Excel (.xlsx) export, up to 500 reports on the first
            sheet. Each report is graded and ranked in a minute or two. Reports
            already in the queue are skipped.
          </p>
          <label>
            Excel export
            <input
              name="workbook"
              type="file"
              accept=".xlsx"
              required
              disabled={uploading}
            />
          </label>
          <div className="form-actions">
            <button disabled={uploading}>
              {uploading ? "Uploading…" : "Upload and analyze"}
            </button>
          </div>
        </form>
      )}
      <div className="worklist-toolbar queue-filters">
        <div className="qf-row">
        {(!!history.data?.length || batchId) && (
          <label className="inline">
            Uploaded file
            <select
              value={batchId} className={batchId ? "is-set" : undefined}
              onChange={(e) => {
                setError("");
                setParams(e.target.value ? { batch: e.target.value } : {});
              }}
            >
              <option value="">All uploads</option>
              {batchId && !history.data?.some((item) => item.id === batchId) && (
                <option value={batchId}>Selected upload</option>
              )}
              {history.data?.map((item) => (
                <option value={item.id} key={item.id}>
                  {new Date(item.uploaded_at).toLocaleString()} ·{" "}
                  {item.report_count} reports
                  {item.new_count < item.report_count
                    ? ` (${item.new_count} new)`
                    : ""}
                </option>
              ))}
            </select>
          </label>
        )}
        {!batchId && (
          <>
            <label className="inline">
              Show reports
              <select
                value={filter} className={filter !== "all" ? "is-set" : undefined}
                onChange={(e) => setFilter("filter", e.target.value)}
              >
                {Object.entries(filters).map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            <label className="inline">
              Priority
              <select
                value={extra.tier || ""} className={extra.tier ? "is-set" : undefined}
                onChange={(e) => setFilter("tier", e.target.value)}
              >
                <option value="">Any priority</option>
                {["immediate", "secondary", "routine"].map((t) => (
                  <option key={t} value={t}>
                    {TIER_NAMES[t]}
                  </option>
                ))}
              </select>
            </label>
            <label className="inline">
              Location
              <select
                value={extra.location || ""} className={extra.location ? "is-set" : undefined}
                onChange={(e) => setFilter("location", e.target.value)}
              >
                <option value="">All locations</option>
                {filterOptions.data?.locations.map((v) => (
                  <option key={v} value={v}>{properName(v)}</option>
                ))}
              </select>
            </label>
            <label className="inline">
              Service
              <select
                value={extra.service || ""} className={extra.service ? "is-set" : undefined}
                onChange={(e) => setFilter("service", e.target.value)}
              >
                <option value="">All services</option>
                {filterOptions.data?.services.map((v) => (
                  <option key={v} value={v}>{properName(v)}</option>
                ))}
              </select>
            </label>
          </>
        )}
        </div>
        {!batchId && (
          <div className="qf-row2">
            <fieldset className="qf-dates">
              <legend>Event date</legend>
            <label className="inline">
              From
              <input
                type="date"
                value={extra.from || ""} className={extra.from ? "is-set" : undefined}
                min={filterOptions.data?.date_min || undefined}
                max={filterOptions.data?.date_max || undefined}
                onChange={(e) => setFilter("from", e.target.value)}
              />
            </label>
            <label className="inline">
              To
              <input
                type="date"
                value={extra.to || ""} className={extra.to ? "is-set" : undefined}
                min={filterOptions.data?.date_min || undefined}
                max={filterOptions.data?.date_max || undefined}
                onChange={(e) => setFilter("to", e.target.value)}
              />
            </label>
            </fieldset>
            <button
              type="button"
              className="secondary compact clear-filters"
              disabled={filter === "all" && !Object.keys(extra).length}
              onClick={() => setParams({})}
            >
              Clear filters
            </button>
          </div>
        )}
      </div>
      {history.error && (
        <ErrorNote text="Upload history could not load. Refresh the worklist to retry." />
      )}
      {batch && (
        <section className="panel report-form" aria-label="Batch summary" data-tour="batch">
          <h2>Uploaded {new Date(batch.uploaded_at).toLocaleString()}</h2>
          <p>
            {batch.report_count} reports in the file · {batch.new_count} new
            {batch.report_count > batch.new_count &&
              ` · ${batch.report_count - batch.new_count} already in the queue (skipped)`}
          </p>
          {batch.fixture_mode && <Tag kind="watch">Sample mode</Tag>}
          {batch.status === "processing" && (
            <Loading
              text={
                batch.analyzed_count != null
                  ? `Grading reports: ${batch.analyzed_count} of ${batch.report_count} done…`
                  : "Grading reports…"
              }
            />
          )}
          {batch.status === "complete" && (
            <>
              <div className="row" aria-label="Priority counts">
                {Object.entries(TIER_NAMES).map(([tier, label]) => (
                  <Tag
                    key={tier}
                    kind={tier === "immediate" ? "watch" : undefined}
                  >
                    {label}: {batch.counts[tier as keyof typeof batch.counts] ?? 0}
                  </Tag>
                ))}
              </div>
              <p className="muted">
                Review first: likely harm, or mentions a death or cardiac
                arrest. Review next: grade D or above. Routine: grade C or
                below. Hover a label in the table for details.
              </p>
            </>
          )}
          {(batch.status === "failed" || batch.status === "interrupted") && (
            <>
              <p role="status">
                Grading{" "}
                {batch.status === "failed" ? "failed" : "was interrupted"}. The
                reports are saved; try again.
              </p>
              <button
                className="secondary"
                disabled={retrying}
                onClick={retryBatch}
              >
                Try grading again
              </button>
            </>
          )}
        </section>
      )}
      {show && (
        <form
          id="new-report"
          className="panel form report-form"
          onSubmit={submit}
          aria-busy={busy}
        >
          <h2>Add one report</h2>
          <p className="muted">
            For a single report that is not in an export. Fields marked * are
            required. Use made-up examples only in this prototype.
          </p>
          <div className="form-grid">
            <label>
              Report ID *
              <input
                name="event_id"
                required
                maxLength={100}
                autoFocus
                defaultValue={"MANUAL-" + Date.now().toString(36).toUpperCase()}
              />
            </label>
            <label>
              Event date *
              <input type="date" name="event_date" required />
            </label>
            <label>
              Location
              <input name="location_name" />
            </label>
            <label>
              Facility
              <input name="facility" />
            </label>
          </div>
          <label>
            Report narrative *
            <textarea
              name="event_comments"
              required
              minLength={10}
              maxLength={30000}
            />
          </label>
          <div className="form-actions">
            <button disabled={busy}>
              {busy ? "Saving…" : "Save and grade"}
            </button>
          </div>
        </form>
      )}
      {events.data && !events.data.items.length && events.data.total > 0 ? (
        <div className="empty">
          <h2>No reports on this page</h2>
          <p>The list may have changed since you last opened it.</p>
          <button className="secondary" onClick={() => paginate(1)}>
            Return to first page
          </button>
        </div>
      ) : events.data?.total === 0 && (filter !== "all" || Object.keys(extra).length > 0) ? (
        <div className="empty result-note" role="status">
          <h2>No reports match these filters</h2>
          <p>Change or clear the filters above to see reports.</p>
          <button
            className="secondary"
            onClick={() => setParams({})}
          >
            Clear filters
          </button>
        </div>
      ) : (
        <EventTable
          events={events.data?.items || []}
          loading={events.loading}
          error={events.error}
          batchId={batchId}
          batchProcessing={processing}
        />
      )}
      <div className="pagination">
        <span>
          {events.data?.total?.toLocaleString() ?? "—"} reports · Showing{" "}
          {events.data?.items.length ? offset + 1 : 0}–
          {events.data?.items.length ? offset + events.data.items.length : 0}
        </span>
        <button
          className="secondary"
          disabled={events.loading || offset === 0}
          onClick={() => paginate(Math.max(1, page - 1))}
        >
          Previous
        </button>
        <button
          className="secondary"
          disabled={events.loading || offset + 50 >= (events.data?.total || 0)}
          onClick={() => paginate(page + 1)}
        >
          Next
        </button>
        <button className="secondary" onClick={() => setTick(tick + 1)}>
          <RefreshCw size={14} />
          Refresh
        </button>
      </div>
    </>
  );
}
// How alike two narratives read, in words. Bands are on the MiniLM cosine
// similarity the search ranks by; the number itself stays in the tooltip.
/** A label only for matches that read almost the same; between two full
 * reports the closest match is typically ~0.72, so most get none. */
export function closeness(similarity: number) {
  return similarity >= 0.8 ? "Very close match" : "";
}
function Matches({
  matches,
  historical = true,
}: {
  matches: Match[];
  historical?: boolean;
}) {
  return (
    <ol className="matches">
      {matches.map((m) => (
        <li key={m.event_id}>
          <Link to={"/events/" + m.event_id}>
            <div className="match-head">
              <b>{m.source_event_id || "Matching report"}</b>
              {historical && closeness(m.similarity) && (
                <span
                  className="similarity"
                  title={`Text similarity ${m.similarity.toFixed(2)} (1.00 = identical wording)`}
                >
                  {closeness(m.similarity)}
                </span>
              )}
            </div>
            <small>
              {[m.event_date, m.location_name, properName(m.encounter_service)]
                .filter(Boolean)
                .join(" · ")}
              {m.grade ? ` · AI grade ${m.grade}` : ""}
              {m.event_type_label ? ` · ${m.event_type_label}` : ""}
            </small>
            {m.snippet && <p className="match-snippet">{m.snippet}</p>}
            <div className="match-why">
              <span className="why-label">Why it matched:</span>
              {m.reasons?.length ? (
                <>
                  {m.reasons.map((r) => (
                    <Tag key={r}>{r}</Tag>
                  ))}
                  {m.reasons.every((r) => /^Same (location|service)/.test(r)) && (
                    <span className="muted">
                      Only the setting matches, not the event itself
                    </span>
                  )}
                </>
              ) : (
                <span className="muted">Similar overall wording</span>
              )}
              {!!m.shared_terms?.length && (
                <span className="muted">
                  Shared words: {m.shared_terms.join(", ")}
                </span>
              )}
            </div>
          </Link>
        </li>
      ))}
      {!matches.length && (
        <div className="result-note" role="status">
          <b>
            {historical
              ? "No earlier reports from the past year to compare with."
              : "No close matches. Try describing what happened in a few plain words, or remove a filter."}
          </b>
        </div>
      )}
    </ol>
  );
}
const grades = ["A", "B1", "B2", "C", "D", "E", "F", "G", "H", "I"],
  codes = ["ADR", "C", "E", "EQ", "FALL", "I", "ME", "O", "SH", "SI", "T"];
const GRADE_ORDER = ["A", "B1", "B2", "C", "D", "E", "F", "G", "H", "I"];

function reviewTier(a: AI | null) {
  const sev = a?.severity;
  if (!sev) return null;
  if (a!.safety_flags?.length || sev.priority_flag) return "immediate";
  return HARM_GRADES.includes(sev.grade) || sev.grade === "D" ? "secondary" : "routine";
}

/** The key facts of a report in one strip, read before the narrative. */
function ReportGlance({ r, a }: { r: Event; a: AI | null }) {
  const sev = a?.severity;
  const tier = reviewTier(a);
  const why = a?.safety_flags?.length
    ? a.safety_flags.join(", ")
    : sev?.priority_flag
      ? "AI harm estimate above the review cutoff"
      : tier
        ? TIER_HELP[tier]
        : "";
  const meds = r.facts?.medications || [];
  const factors = r.facts?.contributing_factors || [];
  return (
    <section className="panel glance" aria-label="Report at a glance">
      <div className="glance-item glance-priority">
        <small>Priority</small>
        <Tag kind={tier === "immediate" ? "watch" : undefined}>
          {tier === "immediate" && <AlertTriangle size={13} />}
          {tier ? TIER_NAMES[tier] : a?.status === "pending" ? "Grading…" : "Not graded"}
        </Tag>
        {why && <span className="muted">{why}</span>}
      </div>
      <div className="glance-item">
        <small>AI-suggested grade</small>
        <b>{sev ? gradeText(sev.grade) : "—"}</b>
        {sev && <span className="muted">Chance of harm {pct(sev.harm_probability_calibrated)}</span>}
      </div>
      <div className="glance-item">
        <small>Event type (AI)</small>
        <b>{a?.event_type?.event_type_label || "—"}</b>
      </div>
      <div className="glance-item">
        <small>Where</small>
        <b>{r.location_name || "Not supplied"}</b>
        {r.encounter_service && <span className="muted">{properName(r.encounter_service)}</span>}
      </div>
      <div className="glance-item">
        <small>When</small>
        <b>{r.event_date}</b>
        {r.event_time && <span className="muted">{r.event_time.slice(0, 5)}</span>}
      </div>
      <div className="glance-item">
        <small title="Picked out by matching words, not by the AI. Check against the narrative.">
          Medications mentioned
        </small>
        <div className="row">
          {meds.length ? meds.map((m) => <Tag key={m}>{drugName(m)}</Tag>) : <span className="muted">None</span>}
        </div>
      </div>
      <div className="glance-item">
        <small title="Picked out by matching phrases such as handoff, pump or mislabeled. Check against the narrative.">
          Possible factors
        </small>
        <div className="row">
          {factors.length ? factors.map((f) => <Tag key={f}>{f}</Tag>) : <span className="muted">None found</span>}
        </div>
      </div>
    </section>
  );
}

/** Grades A–I as one bar from least to most severe, with the AI's grade
 * marked and how sure it is of each grade underneath. */
function SeverityScale({ grade, probs }: { grade: string; probs: Record<string, number> }) {
  const top = GRADE_ORDER.map((g) => [g, probs[g] || 0] as [string, number]).sort((x, y) => y[1] - x[1]);
  const [best, second] = top;
  const sure =
    best[1] >= 0.9
      ? `The AI is very sure: ${pct(best[1])} for ${best[0]}.`
      : `Most likely ${best[0]} (${pct(best[1])}), then ${second[0]} (${pct(second[1])}).`;
  return (
    <div className="sev-scale" aria-label={`Suggested grade ${gradeText(grade)} on the A to I scale`}>
      <div className="sev-bars" aria-hidden="true">
        {GRADE_ORDER.map((g) => (
          <span key={g} title={`${g} – ${GRADE_NAMES[g]}: ${pct(probs[g] || 0)}`}>
            {(probs[g] || 0) >= 0.01 && <i style={{ height: Math.max(3, (probs[g] || 0) * 44) }} />}
          </span>
        ))}
      </div>
      <div className="sev-track">
        {GRADE_ORDER.map((g) => (
          <span
            key={g}
            className={"sev-seg sev-" + g + (g === grade ? " current" : "")}
            title={`${g} – ${GRADE_NAMES[g]}`}
          >
            {g}
          </span>
        ))}
      </div>
      <div className="sev-groups">
        <span style={{ flex: 5 }}>No harm</span>
        <span style={{ flex: 2 }}>Temporary harm</span>
        <span style={{ flex: 3 }}>Serious harm</span>
      </div>
      <p className="sev-current">
        <b>{gradeText(grade)}</b>
      </p>
      <p className="muted sev-sure">
        {sure} Hover a letter for its meaning.
      </p>
    </div>
  );
}

function EventDetail() {
  const { id } = useParams();
  const location = useLocation(),
    navigate = useNavigate();
  const [params] = useSearchParams();
  const batchId = params.get("batch");
  const [tick, setTick] = useState(0),
    [n, setN] = useState(5),
    [requestedN, setRequestedN] = useState("5"),
    [saving, setSaving] = useState(false),
    [analyzing, setAnalyzing] = useState(false),
    [error, setError] = useState(""),
    [notice, setNotice] = useState("");
  const report = useLoad<Event>("/events/" + id, tick),
    ai = useLoad<AI>("/events/" + id + "/ai", tick),
    matches = useLoad<Match[]>(`/events/${id}/similar?top_n=${n}`, tick);
  const r = report.data,
    a = ai.data;
  const [nextId, setNextId] = useState<string | null>(null);
  const savedNote = useRef<HTMLDivElement>(null);
  const queueNext = useLoad<{ items: Event[] }>(
    "/events?filter=unreviewed&limit=2",
    tick,
    true,
  );
  useEffect(() => {
    if (nextId !== null)
      savedNote.current?.scrollIntoView?.({ block: "center" });
  }, [nextId, tick]);
  const decisionForm = useRef<HTMLFormElement>(null);
  useEffect(() => {
    setNotice("");
    setError("");
    setNextId(null);
  }, [id]);
  async function feedback(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (saving) return;
    setSaving(true);
    setError("");
    setNotice("");
    const f = new FormData(e.currentTarget);
    try {
      await api(`/events/${id}/feedback`, Object.fromEntries(f));
      window.dispatchEvent(new Event("tour:decision-saved"));
      setNextId("saved");
      setTick(tick + 1);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  }
  async function analyze() {
    if (analyzing) return;
    setAnalyzing(true);
    setError("");
    setNotice("");
    try {
      await api("/ai/analyze", { event_ids: [id] });
      setNotice("Analysis queued. Refresh to see the result.");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setAnalyzing(false);
    }
  }
  return (
    <>
      {location.key !== "default" ? (
        <button className="back link-button" onClick={() => navigate(-1)}>
          ← Back
        </button>
      ) : (
        <Link
          className="back"
          to={
            batchId
              ? `/worklist?batch=${encodeURIComponent(batchId)}`
              : "/worklist"
          }
        >
          ← Review queue
        </Link>
      )}
      <Heading
        eyebrow="Safety report"
        title={
          r?.event_id ||
          (report.error ? "Report unavailable" : "Loading report…")
        }
        description={
          report.error
            ? "We couldn't find this report. The link may be wrong, or the report was removed."
            : "Read the report, check the AI's suggestion, then record your decision."
        }
        action={
          <div className="row">
            <button
              className="secondary"
              disabled={saving || analyzing}
              onClick={() => setTick(tick + 1)}
            >
              <RefreshCw size={16} />
              Refresh
            </button>
            {r && (
              <a className="button secondary" href="#analyst-decision">
                Skip to decision <ArrowRight size={16} />
              </a>
            )}
          </div>
        }
      />
      <ErrorNote text={error || (r ? ai.error : "")} />
      {report.error && (
        <Link className="button" to="/worklist">
          Go to the review queue
        </Link>
      )}
      {report.loading && <Loading text="Loading report…" />}
      {notice && (
        <div className="notice" role="status">
          {notice}
        </div>
      )}
      {r && <ReportGlance r={r} a={a} />}
      {r && (
        <div className="detail-grid report-grid">
          <div className="report-top">
            <section className="panel" data-tour="narrative">
              <div className="section-title">
                <h2>What happened</h2>
                <span className="muted">In the reporter's words</span>
              </div>
              <p className="narrative">{r.event_comments}</p>
              <details className="more-fields">
              <summary>All report fields</summary>
              <div className="metadata">
                {[
                  ["Event date", r.event_date],
                  ["Event time", r.event_time],
                  ["Date received", r.date_received],
                  ["Location", r.location_name],
                  ["Location code", r.location_code],
                  ["Service", properName(r.encounter_service)],
                  ["Facility", r.facility],
                  ["Age at encounter", r.age_at_encounter?.toString() || ""],
                  [
                    "Prescribed medication / dose",
                    [r.prescribed_medication, r.prescribed_dose]
                      .filter(Boolean)
                      .join(" · "),
                  ],
                  [
                    "Administered medication / dose",
                    [r.administered_medication, r.administered_dose]
                      .filter(Boolean)
                      .join(" · "),
                  ],
                  [
                    "Suspect medication / dose",
                    [r.suspect_medication, r.suspect_dose]
                      .filter(Boolean)
                      .join(" · "),
                  ],
                ]
                  .filter(([, v]) => v)
                  .map(([k, v]) => (
                    <div key={k}>
                      <small>{k}</small>
                      <b>{v}</b>
                    </div>
                  ))}
              </div>
              </details>
            </section>
          </div>
          <aside className="report-aside">
            <section className="panel ai-panel" data-tour="ai">
              <div className="section-title">
                <h2>
                  <Activity size={18} /> AI suggestions
                </h2>
                <Tag>
                  {{ complete: "Done", partial: "Partly done", failed: "Failed", pending: "Working…" }[
                    a?.status || "pending"
                  ] || a?.status}
                </Tag>
              </div>
              {ai.loading && <Loading text="Loading suggestions…" />}
              {a?.severity ? (
                <>
                  <h3 className="ai-sub">Suggested grade</h3>
                  <SeverityScale
                    grade={a.severity.grade}
                    probs={a.severity.grade_probabilities}
                  />
                  {a.severity.fixture && (
                    <Tag kind="watch">Sample mode: not a real prediction</Tag>
                  )}
                  {!!a.safety_flags?.length &&
                  !HARM_GRADES.includes(a.severity.grade) ? (
                    <p className="callout">
                      The AI suggests grade {a.severity.grade} (no harm), but the
                      report {a.safety_flags.join(" and ").toLowerCase()}. Treat
                      the AI grade as unreliable here and read the narrative
                      closely.
                    </p>
                  ) : HARM_GRADES.includes(a.severity.grade) !==
                    a.severity.harm_probability_calibrated >= 0.5 ? (
                    <p className="callout">
                      The AI's most likely grade is {a.severity.grade} (
                      {HARM_GRADES.includes(a.severity.grade) ? "harm" : "no harm"}),
                      but its overall chance of harm is{" "}
                      {pct(a.severity.harm_probability_calibrated)}: it is unsure
                      about this report. Read the narrative closely.
                    </p>
                  ) : null}
                  {!!a.severity.harm_words?.length && (
                    <div className="why-flagged">
                      <h3>Why this score</h3>
                      <p
                        className="muted"
                        title={
                          a.severity.explainer
                            ? "The grade comes from a model that reads the whole report and cannot point to single words. These words come from a simpler word-counting model run on the same report; the two usually agree. \"not\" or \"no\" is not understood."
                            : "\"not\" or \"no\" is not understood."
                        }
                      >
                        Words that pushed the harm score up. They show what the
                        AI noticed, not what caused the event.
                      </p>
                      <WordList words={a.severity.harm_words} />
                    </div>
                  )}
                </>
              ) : (
                !ai.loading && (
                  <p className="unavailable">
                    {a?.status === "pending"
                      ? "Grading… press Refresh in a moment."
                      : "The AI could not grade this report."}
                  </p>
                )
              )}
              <p className="ai-type">
                <span className="muted">Suggested event type</span>{" "}
                {a?.event_type ? (
                  <>
                    <b>{a.event_type.event_type_label}</b>{" "}
                    <span className="muted">
                      ({a.event_type.confidence > 0.99 ? "over 99%" : pct(a.event_type.confidence)} sure
                      {a.event_type.fixture ? ", sample" : ""})
                    </span>
                  </>
                ) : (
                  !ai.loading && (
                    <span className="unavailable">
                      {a?.status === "pending" ? "working on it…" : "not available"}
                    </span>
                  )
                )}
              </p>
              <ErrorNote
                text={
                  a
                    ? Object.entries(a.errors)
                        .map(([k, v]) => `${k}: ${v}`)
                        .join(" · ")
                    : ""
                }
              />
              <details>
                <summary>Technical details</summary>
                <p className="muted">
                  Re-run the AI if it failed or the models were updated.
                </p>
                <button
                  className="secondary compact"
                  onClick={analyze}
                  disabled={analyzing || ai.loading}
                >
                  {analyzing ? "Starting…" : "Re-run AI"}
                </button>
                <small>{a?.created_at}</small>
                {Object.entries(a?.model_versions || {}).map(([k, v]) => (
                  <p className="version" key={k}>
                    {k}: {v}
                  </p>
                ))}
              </details>
            </section>
            <section
              className="panel decision"
              data-tour="decision"
              id="analyst-decision"
              tabIndex={-1}
            >
              <h2>
                <CheckCircle2 size={18} /> Your decision
              </h2>
              <p className="muted">
                After reading the report, choose the grade and event type you
                think are right. The AI's suggestion is kept separately.
              </p>
              {r.analyst_decisions?.map((d) => (
                <div className="saved-decision" key={d.id}>
                  <b>Grade {gradeText(d.grade)}</b>
                  <div>Event type: {eventTypeName(d.event_type_code)}</div>
                  <p>{d.note || "No note"}</p>
                  <small>
                    Saved by {d.reviewer_name || "Local analyst"} on{" "}
                    {new Date(d.created_at).toLocaleString()}
                  </small>
                </div>
              ))}
              {nextId !== null && (
                <div className="notice" role="status" ref={savedNote}>
                  Decision saved.
                </div>
              )}
              <form
                className="form"
                onSubmit={feedback}
                aria-busy={saving}
                key={r.analyst_decisions?.length || 0}
                ref={decisionForm}
              >
                <div className="form-grid">
                  <label>
                    Grade
                    <select name="grade" required defaultValue="">
                      <option value="" disabled>
                        Choose a grade
                      </option>
                      {grades.map((g) => (
                        <option key={g} value={g}>
                          {gradeText(g)}
                        </option>
                      ))}
                    </select>
                    {a?.severity && (
                      <small className="muted">
                        AI suggested {gradeText(a.severity.grade)}
                      </small>
                    )}
                  </label>
                  <label>
                    Event type
                    <select name="event_type_code" required defaultValue="">
                      <option value="" disabled>
                        Choose an event type
                      </option>
                      {EVENT_TYPES.map(([c, name]) => (
                        <option key={c} value={c}>
                          {name}
                        </option>
                      ))}
                    </select>
                    {a?.event_type && (
                      <small className="muted">
                        AI suggested {a.event_type.event_type_label}
                      </small>
                    )}
                  </label>
                </div>
                {a?.severity && (
                  <button
                    type="button"
                    className="secondary compact"
                    onClick={() => {
                      const form = decisionForm.current;
                      if (!form) return;
                      const grade = form.elements.namedItem("grade") as HTMLSelectElement;
                      const type = form.elements.namedItem(
                        "event_type_code",
                      ) as HTMLSelectElement;
                      grade.value = a.severity!.grade;
                      const code = EVENT_TYPES.find(
                        ([, name]) => name === a.event_type?.event_type_label,
                      )?.[0];
                      if (code) type.value = code;
                    }}
                  >
                    Use the AI's suggestion
                  </button>
                )}
                <details className="note-field">
                  <summary>Add a note (optional)</summary>
                  <label>
                    <span className="sr-only">Note</span>
                    <textarea name="note" maxLength={2000} />
                  </label>
                </details>
                <button disabled={saving}>
                  {saving
                    ? "Saving…"
                    : r.analyst_decisions?.length
                      ? "Save a changed decision"
                      : "Save decision"}
                </button>
              </form>
              {queueNext.data &&
                (queueNext.data.items.find((e) => e.id !== id) ? (
                  <Link
                    className="button secondary next-report"
                    data-tour="next-report"
                    to={
                      "/events/" +
                      queueNext.data.items.find((e) => e.id !== id)!.id
                    }
                  >
                    Next report in the queue <ArrowRight size={16} />
                  </Link>
                ) : (
                  <p className="muted">No more reports waiting for review.</p>
                ))}
            </section>
          </aside>
          <div className="report-rest">
            <section className="panel" data-tour="similar">
              <div className="section-title">
                <h2>Similar earlier reports</h2>
                <form
                  className="row"
                  onSubmit={(event) => {
                    event.preventDefault();
                    setN(Number(requestedN));
                  }}
                >
                  <label className="inline">
                    Show{" "}
                    <select
                      aria-label="Number of similar reports"
                      value={requestedN}
                      onChange={(e) => {
                        setRequestedN(e.target.value);
                        setN(Number(e.target.value));
                      }}
                    >
                      {[5, 10, 25].map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </select>
                  </label>
                </form>
              </div>
              <p className="muted">
                Reports from up to a year before this one that describe a
                similar event, closest first. Similar does not mean same cause.
              </p>
              {a?.novelty?.novel && (
                <p className="callout">
                  <Tag kind="watch">New kind of event</Tag> This report is less
                  like the reports before it (up to a year back) than 95% of
                  reports are. The list below is the closest there is, but
                  none is close. It may be a kind of event the hospital has not
                  seen recently, so it is worth a close look.
                </p>
              )}
              {a && a.status !== "pending" && a.novelty == null && (
                <p className="muted">
                  Too few earlier reports to judge whether this is a new kind
                  of event.
                </p>
              )}
              <ErrorNote text={matches.error} />
              {matches.loading && (
                <Loading text="Finding historical matches…" />
              )}
              {matches.data && <Matches matches={matches.data} />}
            </section>
            <section className="panel">
              <h2>Part of these themes</h2>
              <p className="muted">
                Groups of reports that describe similar events. Open one to see
                how often it happens.
              </p>
              {a?.themes.map((m) => {
                const status = a.trend_context.find(
                  (t) => t && t.theme_id === m.theme_id,
                )?.status;
                return (
                  <Link
                    className="theme-row"
                    to={"/trends/" + m.theme_id}
                    key={m.theme_id}
                  >
                    <Layers3 size={16} />
                    {themeName(m.label)}
                    <span className="muted">
                      {m.membership_score >= 0.85 ? "Strong fit" : "Fits"}
                    </span>
                    {status && <Tag kind={status}>{TREND_WORDS[status]}</Tag>}
                  </Link>
                );
              })}
              {!ai.loading && !ai.error && !a?.themes.length && (
                <p className="muted">Not part of any theme yet.</p>
              )}
            </section>
          </div>
        </div>
      )}
    </>
  );
}
// order: "grade" keeps A..I order; otherwise largest first. limit hides the tail.
function Distribution({
  title,
  values,
  order = "size",
  limit = 0,
  name = (k: string) => k,
  percent = false,
}: {
  title: string;
  values: Record<string, number>;
  order?: "grade" | "size";
  limit?: number;
  name?: (key: string) => string;
  percent?: boolean;
}) {
  let entries = Object.entries(values).filter(([k]) => k !== "unavailable");
  entries =
    order === "grade"
      ? entries.sort(([a], [b]) => grades.indexOf(a) - grades.indexOf(b))
      : entries.sort(([, a], [, b]) => b - a);
  const rest = limit && entries.length > limit ? entries.slice(limit) : [];
  if (rest.length) entries = entries.slice(0, limit);
  const max = Math.max(...entries.map(([, v]) => v), 0.001);
  return (
    <div className="distribution">
      <h3>{title}</h3>
      {entries.map(([label, value]) => (
        <div key={label}>
          <span>{name(label)}</span>
          <div className="track">
            <i style={{ width: `${(value / max) * 100}%` }} />
          </div>
          <b>
            {percent
              ? `${Math.round(value * 100)}%`
              : Number.isInteger(value)
                ? value
                : value.toFixed(2)}
          </b>
        </div>
      ))}
      {!!rest.length && (
        <p className="muted">
          and {rest.length} more ({rest.reduce((n, [, v]) => n + v, 0)} reports)
        </p>
      )}
    </div>
  );
}
function Trends() {

  const [tick, setTick] = useState(0),
    [notice, setNotice] = useState(""),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  const patterns = useLoad<Pattern[]>("/patterns", tick);
  const health = useLoad<Health>("/health", tick);
  async function rebuild() {
    if (busy) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await api("/patterns/rebuild", {});
      setNotice("Regrouping themes. This takes 5–10 minutes; the app keeps working meanwhile.");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <Heading
        title="Themes & trends"
        description="Reports that describe similar events are grouped into themes. See how often each theme comes up, and which ones are rising."
        action={
          <div className="row">
            <button
              className="secondary"
              onClick={() => {
                setTick(tick + 1);
                setNotice("");
                setError("");
              }}
            >
              <RefreshCw size={16} />
              Refresh
            </button>
          </div>
        }
      />
      <ErrorNote text={error || patterns.error || health.error} />
      {health.data && health.data.rebuild.status !== "idle" && (
        <p className="muted">
          {{
            queued: "Regrouping themes shortly. The app keeps working meanwhile.",
            running: "Regrouping themes (about 5–10 minutes). The app keeps working meanwhile.",
            complete: "Themes were just regrouped.",
            failed: "Regrouping themes failed.",
          }[health.data.rebuild.status] || health.data.rebuild.status}
        </p>
      )}
      <ErrorNote text={health.data?.rebuild.error || ""} />
      {notice && (
        <div className="notice" role="status">
          {notice}
        </div>
      )}
      <ThemeTrendsPanel />
      {patterns.loading && <Loading text="Loading themes…" />}
      {patterns.data && !!patterns.data.length && (
        <section className="panel" data-tour="rising-briefing">
          <div className="section-title">
            <h2>Rising this week</h2>
            <span className="muted">
              All {patterns.data.length} themes are in the table above
            </span>
          </div>
          <RisingBriefing patterns={patterns.data} />
        </section>
      )}
      {patterns.data?.length === 0 && (
        <Empty text="No themes yet. Themes appear once enough reports have been uploaded." />
      )}
      <div className="footnote">
        New reports join existing themes as soon as they are graded. Themes are
        fully regrouped automatically once about a day's worth of new reports
        has arrived
        {health.data?.regrouped_at
          ? ` (last regrouped ${new Date(health.data.regrouped_at).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" })})`
          : ""}
        .{" "}
        <button
          type="button"
          className="link-button"
          disabled={
            busy ||
            health.loading ||
            ["queued", "running"].includes(health.data?.rebuild.status || "")
          }
          onClick={rebuild}
        >
          Regroup now
        </button>
        <br />
        "Rising" compares the last full week with the 8 weeks before it. A rise
        in reports can mean more events or more reporting.
      </div>
    </>
  );
}
function TrendDetail() {
  const { id } = useParams();
  const [tick, setTick] = useState(0),
    [renaming, setRenaming] = useState(false),
    [renameError, setRenameError] = useState("");
  async function rename(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const name = String(new FormData(e.currentTarget).get("name") || "").trim();
    setRenameError("");
    try {
      await api(`/patterns/${encodeURIComponent(id || "")}/name`, { name });
      setRenaming(false);
      setTick((t) => t + 1);
    } catch (err) {
      setRenameError((err as Error).message);
    }
  }
  const pattern = useLoad<Pattern>("/patterns/" + id, tick, true),
    events = useLoad<{ items: Event[]; total: number }>(
      "/patterns/" + id + "/events",
    );
  const p = pattern.data;
  return (
    <>
      <Link className="back" to="/trends">
        ← All themes
      </Link>
      <Heading
        title={
          (p?.name && themeName(p.name)) ||
          (pattern.error ? "Pattern unavailable" : "Loading pattern…")
        }
        description="Reports that describe similar events. A report can belong to more than one theme."
      />
      <ErrorNote text={pattern.error || events.error} />
      {pattern.loading && <Loading text="Loading pattern…" />}
      {p && (
        <>
          <div className="detail-grid">
            <section className={"panel " + (p.trend?.status || "")}>
              <div className="section-title">
                <h2>Last 9 weeks</h2>
                {p.trend && (
                  <Tag kind={p.trend.status}>{TREND_WORDS[p.trend.status]}</Tag>
                )}
              </div>
              {p.trend && (
                <>
                  <Spark trend={p.trend} large />
                  <p>
                    {p.trend.current_count} reports in the week{" "}
                    {p.trend.period_start} to {p.trend.period_end}, usually
                    about {p.trend.baseline_count.toFixed(1)} a week ·{" "}
                    {change(p.trend)}
                  </p>
                </>
              )}
              <h3>Words common in this theme</h3>
              <div className="row">
                {p.keywords.map((k) => (
                  <Tag key={k}>{k}</Tag>
                ))}
              </div>
              {renaming ? (
                <form className="row rename-form" onSubmit={rename}>
                  <label className="inline">
                    New name
                    <input
                      name="name"
                      defaultValue={p.name}
                      minLength={2}
                      maxLength={80}
                      required
                      autoFocus
                    />
                  </label>
                  <button className="compact">Save name</button>
                  <button
                    type="button"
                    className="secondary compact"
                    onClick={() => setRenaming(false)}
                  >
                    Cancel
                  </button>
                </form>
              ) : (
                <button
                  className="secondary compact"
                  onClick={() => setRenaming(true)}
                >
                  Rename this theme
                </button>
              )}
              <ErrorNote text={renameError} />
              <p className="muted">
                {p.renamed
                  ? "Named by an analyst. The name is kept when themes are updated."
                  : "Named automatically from its common words. Give it a clearer name if you can."}
              </p>
            </section>
            <section className="panel">
              <h2>About this theme</h2>
              <dl>
                <dt>Reports</dt>
                <dd>{p.event_count}</dd>
                <dt>First seen</dt>
                <dd>{p.first_seen}</dd>
                <dt>Last seen</dt>
                <dd>{p.last_seen}</dd>
              </dl>
              <h3>Typical reports in this theme</h3>
              {p.representative_event_ids.map((key, i) => {
                const ev = events.data?.items.find((e) => e.id === key);
                return (
                  <Link className="theme-row" key={key} to={"/events/" + key}>
                    {ev ? ev.event_id : `Example ${i + 1}`}
                    {ev && (
                      <span className="muted truncate">{ev.event_comments}</span>
                    )}
                    <ArrowUpRight size={16} />
                  </Link>
                );
              })}
            </section>
          </div>
          <ThemeTrendsPanel themeId={id} />
          <div className="three-grid">
            <section className="panel">
              <Distribution
                title="Suggested event types"
                values={p.event_type_distribution}
                name={eventTypeName}
                limit={5}
              />
            </section>
            <section className="panel">
              <Distribution
                title="Suggested grades"
                values={p.severity_distribution}
                order="grade"
              />
            </section>
            <section className="panel">
              <Distribution
                title="Locations"
                values={p.location_distribution}
                limit={5}
              />
            </section>
          </div>
          <div className="section-title">
            <h2>Reports in this theme</h2>
            <span>
              {(events.data?.total || 0) > (events.data?.items.length || 0)
                ? `Showing ${events.data?.items.length} of ${events.data?.total}`
                : `${events.data?.total || 0} reports`}
            </span>
          </div>
          <EventTable
            events={events.data?.items || []}
            loading={events.loading}
            error={events.error}
          />
        </>
      )}
    </>
  );
}
const SEARCH_EXAMPLES = [
  "Insulin given twice, blood sugar dropped",
  "Patient fell getting out of bed",
  "Wrong patient label on a blood sample",
  "Infusion pump alarm during handoff",
];

const longDate = (iso: string) =>
  new Date(iso + "T00:00:00").toLocaleDateString(undefined, {
    day: "numeric",
    month: "short",
    year: "numeric",
  });

function SearchPage() {
  const [query, setQuery] = useState(""),
    [n, setN] = useState(10),
    [location, setLocation] = useState(""),
    [service, setService] = useState(""),
    [dateFrom, setDateFrom] = useState(""),
    [dateTo, setDateTo] = useState(""),
    [matches, setMatches] = useState<Match[] | null>(null),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const options = useLoad<FilterOptions>("/filters");
  const clear = () => setMatches(null);
  async function run(text: string) {
    if (busy || text.trim().length < 3) return;
    setBusy(true);
    setError("");
    setMatches(null);
    try {
      setMatches(
        await api("/search", {
          query: text,
          top_n: n,
          location_name: location,
          encounter_service: service,
          date_from: dateFrom || null,
          date_to: dateTo || null,
        }),
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  function search(e: React.FormEvent) {
    e.preventDefault();
    run(query);
  }
  const o = options.data;
  const filtered = !!(location || service || dateFrom || dateTo);
  return (
    <>
      <Heading
        title="Search reports"
        description="Describe an event in your own words. Reports describing something similar are listed first, even when they use different words."
      />
      <section className="panel search-hero" data-tour="search">
        <form onSubmit={search} aria-busy={busy}>
          <fieldset disabled={busy}>
            <label className="search-label" htmlFor="search-query">
              What happened?
            </label>
            <div className="search-bar">
              <Search size={20} className="search-icon" aria-hidden="true" />
              <input
                id="search-query"
                type="text"
                required
                minLength={3}
                autoComplete="off"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  clear();
                }}
                placeholder="Describe the event, for example: insulin given to the wrong patient"
              />
              <button>{busy ? "Searching…" : "Search"}</button>
            </div>
            <div className="search-examples">
              <span>Try:</span>
              {SEARCH_EXAMPLES.map((x) => (
                <button
                  type="button"
                  key={x}
                  className="example-chip"
                  onClick={() => {
                    setQuery(x);
                    run(x);
                  }}
                >
                  {x}
                </button>
              ))}
            </div>
            <div className="search-filters">
              <label>
                Location
                <select
                  value={location} className={location ? "is-set" : undefined}
                  onChange={(e) => {
                    setLocation(e.target.value);
                    clear();
                  }}
                >
                  <option value="">All locations</option>
                  {o?.locations.map((v) => (
                    <option key={v} value={v}>{properName(v)}</option>
                  ))}
                </select>
              </label>
              <label>
                Service
                <select
                  value={service} className={service ? "is-set" : undefined}
                  onChange={(e) => {
                    setService(e.target.value);
                    clear();
                  }}
                >
                  <option value="">All services</option>
                  {o?.services.map((v) => (
                    <option key={v} value={v}>{properName(v)}</option>
                  ))}
                </select>
              </label>
              <label>
                From
                <input
                  type="date"
                  value={dateFrom} className={dateFrom ? "is-set" : undefined}
                  min={o?.date_min || undefined}
                  max={o?.date_max || undefined}
                  onChange={(e) => {
                    setDateFrom(e.target.value);
                    clear();
                  }}
                />
              </label>
              <label>
                To
                <input
                  type="date"
                  value={dateTo} className={dateTo ? "is-set" : undefined}
                  min={o?.date_min || undefined}
                  max={o?.date_max || undefined}
                  onChange={(e) => {
                    setDateTo(e.target.value);
                    clear();
                  }}
                />
              </label>
              <label>
                Show
                <select
                  value={n}
                  onChange={(e) => {
                    setN(Number(e.target.value));
                    clear();
                  }}
                >
                  {[5, 10, 25, 50].map((v) => (
                    <option key={v} value={v}>
                      {v} results
                    </option>
                  ))}
                </select>
              </label>
              {filtered && (
                <button
                  type="button"
                  className="link-button"
                  onClick={() => {
                    setLocation("");
                    setService("");
                    setDateFrom("");
                    setDateTo("");
                    clear();
                  }}
                >
                  Clear filters
                </button>
              )}
            </div>
            {o?.date_min && o.date_max && (
              <p className="search-range">
                Searching {longDate(o.date_min)} to {longDate(o.date_max)}.
              </p>
            )}
          </fieldset>
        </form>
        <ErrorNote text={error || options.error} />
      </section>
      {busy && <Loading text="Searching reports…" />}
      {matches && (
        <section className="panel" aria-label="Search results">
          <div className="section-title" role="status">
            <h2>
              {matches.length} closest {matches.length === 1 ? "report" : "reports"}
            </h2>
            <span className="muted">Closest first</span>
          </div>
          <p className="muted">
            A close match describes a similar event; it does not mean the events
            share a cause.
          </p>
          <Matches matches={matches} historical={false} />
        </section>
      )}
    </>
  );
}
export function App() {
  const { pathname } = useLocation();
  const [tick, setTick] = useState(0);
  const health = useLoad<Health>("/health", tick);
  const me = useLoad<Me>("/me");
  return (
    <TourProvider>
    <div className="app">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>
      <RouteFocus />
      <aside className="sidebar">
        <Link className="brand" to="/dashboard">
          <span>
            <Activity size={26} />
          </span>
          <div>
            MIDAS<small>SAFETY INTELLIGENCE</small>
          </div>
        </Link>
        <div className="workspace-label">ANALYST WORKSPACE</div>
        <nav aria-label="Main navigation">
          {[
            [LayoutDashboard, "Overview", "/dashboard"],
            [ClipboardList, "Review queue", "/worklist"],
            [BarChart3, "Themes & trends", "/trends"],
            [Pill, "Medications", "/medications"],
            [Search, "Search reports", "/search"],
            [BookOpen, "Guide", "/guide"],
          ].map(([Icon, label, to]) => {
            const I = Icon as typeof Search;
            return (
              <NavLink
                key={to as string}
                to={to as string}
                className={({ isActive }) =>
                  isActive ||
                  (to === "/worklist" && pathname.startsWith("/events/")) ||
                  (to === "/dashboard" && pathname === "/")
                    ? "active"
                    : ""
                }
              >
                <I size={18} />
                {label as string}
              </NavLink>
            );
          })}
        </nav>
        <div className="sidebar-bottom">
          <NavLink to="/profile" className={({ isActive }) => "profile-link" + (isActive ? " active" : "")}>
            <CircleUserRound size={20} />
            <span>
              {me.data?.user?.name || "Profile"}
              <small>{me.data?.user ? "Signed in" : me.data ? "Local analyst" : ""}</small>
            </span>
          </NavLink>
        </div>
      </aside>
      <div className="main">
        {/* Shown only when something needs attention. */}
        {(health.error ||
          health.data?.fixture_mode ||
          Object.keys(health.data?.errors || {}).length > 0) && (
          <div
            className={
              "mode-banner " +
              (health.error ? "connection-error" : health.data?.fixture_mode ? "fixture" : "")
            }
          >
            <ShieldCheck size={16} />
            {health.error
              ? "Backend unavailable. Start the local API."
              : health.data?.fixture_mode
                ? "Sample mode: grades and event types are made-up examples, not AI predictions."
                : "Some local models are unavailable. Reports can still be saved and reviewed."}
            <button
              className="icon-button"
              onClick={() => setTick(tick + 1)}
              aria-label="Refresh model status"
            >
              <RefreshCw size={14} />
            </button>
          </div>
        )}
        {health.data?.models.pattern.startsWith("LEXICAL") && (
          <div className="mode-banner">
            Text-matching model not installed: similar reports use simple word matching.
          </div>
        )}
        <main id="main-content" tabIndex={-1}>
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/dashboard" element={<Dashboard />} />
            <Route path="/worklist" element={<Worklist />} />
            <Route path="/events/:id" element={<EventDetail />} />
            <Route path="/trends" element={<Trends />} />
            <Route path="/trends/:id" element={<TrendDetail />} />
            <Route path="/search" element={<SearchPage />} />
            <Route path="/medications" element={<MedicationsPage />} />
            <Route path="/guide" element={<GuidePage />} />
            <Route path="/profile" element={<ProfilePage />} />
            <Route path="/profile/reviews" element={<ReviewsPage />} />
            <Route path="*" element={<Empty text="Page not found" />} />
          </Routes>
        </main>
      </div>
    </div>
    </TourProvider>
  );
}
