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
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  BarChart3,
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
import { MedicationsPage, ThemeTrendsPanel } from "./Insights";
import "./styles.css";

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
const change = (t: Trend) =>
  t.percent_change === null
    ? t.current_count
      ? "New from zero"
      : "No baseline activity"
    : `${t.percent_change >= 0 ? "+" : ""}${t.percent_change.toFixed(0)}%`;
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
  eyebrow: string;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="heading">
      <div>
        <div className="eyebrow">{eyebrow}</div>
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
  return `${Math.round((harmed / total) * 100)}% suggested harm (E–I) · ${total} scored`;
}

// Each word with how many percentage points it moved the harm score.
function WordList({ words, sign }: { words: WordEffect[]; sign: string }) {
  return (
    <ul className="word-list">
      {words.map((w) => (
        <li key={w.term}>
          <span>{w.term}</span>
          <small>
            {sign}
            {Math.abs(w.effect * 100).toFixed(1)} pts
          </small>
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
        <span className="pattern-icon">
          <Layers3 size={18} />
        </span>
        <Tag kind={t?.status}>
          {t?.status === "emerging"
            ? "Emerging pattern"
            : t?.status || "Awaiting baseline"}
        </Tag>
      </div>
      <h3>{pattern.name}</h3>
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
              <small>Last complete week</small>
            </span>
            <span>
              <b>{t.baseline_count.toFixed(1)}</b>
              <small>Weekly baseline</small>
            </span>
            <span className="growth">{change(t)}</span>
          </div>
        </>
      )}
      <div className="card-footer">
        Explore associated cases <ArrowUpRight size={16} />
      </div>
    </Link>
  );
}
const batchTiers = {
  immediate: "Immediate",
  secondary: "Secondary",
  unscored: "Unscored",
  routine: "Routine",
} as const;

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
            <th>Event</th>
            <th>Date / location</th>
            <th>AI event type</th>
            <th>AI severity</th>
            <th>{batchId ? "Batch review tier" : "AI review signal"}</th>
            <th>Analyst review</th>
          </tr>
        </thead>
        <tbody>
          {events.map((e) => (
            <tr
              key={e.id}
              className={e.ai?.severity?.priority_flag ? "priority-row" : ""}
            >
              <td>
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
              <td>
                {e.event_date}
                <small>{e.location_name || "Not supplied"}</small>
              </td>
              <td>
                {e.ai?.event_type?.event_type_label || "Unavailable / pending"}
              </td>
              <td>
                {e.ai?.severity ? (
                  <Tag>
                    Grade {e.ai.severity.grade} ·{" "}
                    {pct(e.ai.severity.harm_probability_calibrated)} harm
                  </Tag>
                ) : (
                  "—"
                )}
              </td>
              <td>
                {batchId ? (
                  <Tag
                    kind={e.batch_tier === "immediate" ? "watch" : undefined}
                  >
                    {e.batch_tier
                      ? batchTiers[e.batch_tier]
                      : batchProcessing
                        ? "Pending"
                        : "Not analyzed"}
                    {e.ai?.severity?.fixture ? " · Fixture" : ""}
                  </Tag>
                ) : e.ai?.severity?.priority_flag ? (
                  <Tag kind="watch">
                    <AlertTriangle size={13} />
                    {e.ai.severity.fixture
                      ? "Fixture priority"
                      : "Priority suggested"}
                  </Tag>
                ) : (
                  <Tag>
                    {e.ai?.status === "complete"
                      ? "No priority flag"
                      : e.ai?.status || "Unanalyzed"}
                  </Tag>
                )}
                {e.ai?.novelty?.novel && <Tag kind="watch">Novel event</Tag>}
              </td>
              <td>
                <span className="review-label">
                  {e.review_status === "reviewed" ? (
                    <>
                      <CheckCircle2 size={14} />
                      Reviewed
                    </>
                  ) : (
                    "Awaiting review"
                  )}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {!events.length && (
        <Empty text="No reports yet. Add a synthetic report to begin." />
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
    unreviewed: "Awaiting review",
    priority: "Priority · awaiting review",
    reviewed: "Reviewed",
    analysis_issues: "Analysis issues",
  };
  const filter = Object.hasOwn(filters, params.get("filter") || "")
    ? params.get("filter")!
    : "all";
  const page = Math.floor(
    Math.max(1, Math.min(1000000, Number(params.get("page")) || 1)),
  );
  const offset = (Math.floor(page) - 1) * 50;
  function paginate(next: number) {
    setParams(
      batchId
        ? { batch: batchId, page: String(next) }
        : { filter, page: String(next) },
    );
  }
  const [tick, setTick] = useState(0),
    [show, setShow] = useState(params.get("new") === "1"),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  const [showUpload, setShowUpload] = useState(false),
    [uploading, setUploading] = useState(false),
    [retrying, setRetrying] = useState(false);
  const history = useLoad<Batch[]>("/batches", tick, true);
  const events = useLoad<{ items: Event[]; total: number; batch?: Batch }>(
    batchId
      ? `/batches/${encodeURIComponent(batchId)}?offset=${offset}&limit=50`
      : `/events?offset=${offset}&limit=50&filter=${filter}`,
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
        eyebrow="ANALYST WORKSPACE"
        title="Safety event worklist"
        description="Review the report, consider the suggestions, record your decision."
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
              {showUpload ? "Cancel upload" : "Upload MIDAS export"}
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
              {show ? "Cancel new report" : "New report"}
            </button>
          </div>
        }
      />
      <ErrorNote text={error || events.error} />
      {showUpload && (
        <form
          id="upload-export"
          className="panel form report-form"
          onSubmit={upload}
          aria-busy={uploading}
        >
          <h2>Upload a MIDAS export</h2>
          <p className="muted">
            Choose an .xlsx workbook with up to 500 reports on the first sheet.
            The local app analyzes the reports and saves a timestamped batch.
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
      <div className="worklist-toolbar">
        <label className="inline">
          Upload batch
          <select
            value={batchId}
            onChange={(e) => {
              setError("");
              setParams(e.target.value ? { batch: e.target.value } : {});
            }}
          >
            <option value="">Entire worklist</option>
            {batchId && !history.data?.some((item) => item.id === batchId) && (
              <option value={batchId}>Selected batch</option>
            )}
            {history.data?.map((item) => (
              <option value={item.id} key={item.id}>
                {new Date(item.uploaded_at).toLocaleString()} ·{" "}
                {item.report_count} reports
              </option>
            ))}
          </select>
        </label>
        {!batchId && (
          <>
            <label className="inline">
              Show reports
              <select
                value={filter}
                onChange={(e) => setParams({ filter: e.target.value })}
              >
                {Object.entries(filters).map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            <span className="muted">
              Filters apply to the entire workspace, not just this page.
            </span>
          </>
        )}
      </div>
      {history.error && (
        <ErrorNote text="Upload history could not load. Refresh the worklist to retry." />
      )}
      {batch && (
        <section className="panel report-form" aria-label="Batch summary">
          <h2>Batch uploaded {new Date(batch.uploaded_at).toLocaleString()}</h2>
          <p>
            {batch.report_count} reports · {batch.new_count} added to the
            worklist
          </p>
          {batch.fixture_mode && (
            <Tag kind="watch">Synthetic classifier fixtures</Tag>
          )}
          {batch.status === "processing" && (
            <Loading text="Analyzing this batch…" />
          )}
          {batch.status === "complete" && (
            <>
              <div className="row" aria-label="Review tier counts">
                {Object.entries(batchTiers).map(([tier, label]) => (
                  <Tag
                    key={tier}
                    kind={tier === "immediate" ? "watch" : undefined}
                  >
                    {label} {batch.counts[tier as keyof typeof batchTiers] ?? 0}
                  </Tag>
                ))}
              </div>
              <p className="muted">
                Immediate follows the model’s priority flag. Unflagged grade D
                or higher is secondary. Lower grades are routine. Unscored
                reports need manual review.
              </p>
            </>
          )}
          {(batch.status === "failed" || batch.status === "interrupted") && (
            <>
              <p role="status">
                Batch analysis{" "}
                {batch.status === "failed" ? "failed" : "was interrupted"}. The
                imported reports are saved.
              </p>
              <button
                className="secondary"
                disabled={retrying}
                onClick={retryBatch}
              >
                Retry batch analysis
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
          <h2>Submit a synthetic report</h2>
          <p className="muted">
            Prototype workspace. Use authored synthetic examples only. Fields
            marked * are required.
          </p>
          <div className="form-grid">
            <label>
              Source event ID *
              <input name="event_id" required maxLength={100} autoFocus />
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
              {busy ? "Saving report…" : "Save report & queue analysis"}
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
      ) : events.data?.total === 0 && filter !== "all" ? (
        <div className="empty">
          <h2>No reports in this view</h2>
          <p>Try another filter or return to all reports.</p>
          <button
            className="secondary"
            onClick={() => setParams({ filter: "all" })}
          >
            Show all reports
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
          {events.data?.total ?? "—"} reports · showing{" "}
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
export function closeness(similarity: number) {
  // Between two full reports the closest match is typically ~0.72.
  if (similarity >= 0.8) return "Very similar";
  if (similarity >= 0.7) return "Similar";
  if (similarity >= 0.6) return "Somewhat similar";
  return "Loosely related";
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
              {historical && (
                <span
                  className="similarity"
                  title={`Text similarity ${m.similarity.toFixed(2)} (1.00 = identical wording)`}
                >
                  {closeness(m.similarity)}
                </span>
              )}
            </div>
            <small>
              {[m.event_date, m.location_name, m.encounter_service]
                .filter(Boolean)
                .join(" · ")}
              {m.grade ? ` · AI grade ${m.grade}` : ""}
              {m.event_type_label ? ` · ${m.event_type_label}` : ""}
            </small>
            {m.snippet && <p className="match-snippet">{m.snippet}</p>}
            <div className="match-why">
              <span className="why-label">Why it matched:</span>
              {m.reasons?.length ? (
                m.reasons.map((r) => <Tag key={r}>{r}</Tag>)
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
        <p className="muted">
          {historical
            ? "No earlier reports from the past year to compare with."
            : "No matching reports. Try different words or remove a filter."}
        </p>
      )}
    </ol>
  );
}
const grades = ["A", "B1", "B2", "C", "D", "E", "F", "G", "H", "I"],
  codes = ["ADR", "C", "E", "EQ", "FALL", "I", "ME", "O", "SH", "SI", "T"];
function EventDetail() {
  const { id } = useParams();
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
  useEffect(() => {
    setNotice("");
    setError("");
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
      setNotice("Analyst decision saved separately from AI suggestions.");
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
      <Link
        className="back"
        to={
          batchId
            ? `/worklist?batch=${encodeURIComponent(batchId)}`
            : "/worklist"
        }
      >
        {batchId ? "← Back to batch" : "← Back to worklist"}
      </Link>
      <Heading
        eyebrow="EVENT REVIEW"
        title={
          r?.event_id ||
          (report.error ? "Report unavailable" : "Loading report…")
        }
        description="Read the original report alongside independent AI suggestions."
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
              <a className="button" href="#analyst-decision">
                Record decision <ArrowRight size={16} />
              </a>
            )}
          </div>
        }
      />
      <ErrorNote text={error || report.error || ai.error} />
      {report.loading && <Loading text="Loading report…" />}
      {notice && (
        <div className="notice" role="status">
          {notice}
        </div>
      )}
      {r && (
        <div className="detail-grid">
          <div>
            <section className="panel">
              <div className="section-title">
                <h2>Report narrative</h2>
                <Tag>Source report</Tag>
              </div>
              <p className="narrative">{r.event_comments}</p>
              <div className="metadata">
                {[
                  ["Event date", r.event_date],
                  ["Event time", r.event_time],
                  ["Date received", r.date_received],
                  ["Location", r.location_name],
                  ["Location code", r.location_code],
                  ["Service", r.encounter_service],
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
                ].map(([k, v]) => (
                  <div key={k}>
                    <small>{k}</small>
                    <b className={!v ? "muted" : ""}>{v || "Not supplied"}</b>
                  </div>
                ))}
              </div>
            </section>
            {r.facts && (
              <section className="panel facts">
                <div className="section-title">
                  <h2>Found in this report</h2>
                  <Tag>Keyword rules, not AI</Tag>
                </div>
                <div>
                  <small className="muted">Medications</small>
                  <div className="row">
                    {r.facts.medications.length ? (
                      r.facts.medications.map((m) => <Tag key={m}>{m}</Tag>)
                    ) : (
                      <span className="muted">None listed on the report</span>
                    )}
                  </div>
                </div>
                <div>
                  <small className="muted">Possible contributing factors</small>
                  <div className="row">
                    {r.facts.contributing_factors.length ? (
                      r.facts.contributing_factors.map((f) => (
                        <Tag key={f}>{f}</Tag>
                      ))
                    ) : (
                      <span className="muted">
                        None of the standard factors were mentioned
                      </span>
                    )}
                  </div>
                </div>
                <p className="muted">
                  Picked out by matching phrases such as "handoff", "pump" or
                  "mislabeled". Check them against the narrative.
                </p>
              </section>
            )}
            <section className="panel">
              <div className="section-title">
                <h2>Similar historical reports</h2>
                <form
                  className="row"
                  onSubmit={(event) => {
                    event.preventDefault();
                    setN(Number(requestedN));
                  }}
                >
                  <label className="inline">
                    Results{" "}
                    <input
                      aria-label="Number of similar reports"
                      type="number"
                      min={1}
                      max={10000}
                      required
                      value={requestedN}
                      onChange={(e) => setRequestedN(e.target.value)}
                    />
                  </label>
                  <button className="secondary compact">Apply</button>
                </form>
              </div>
              <p className="muted">
                Reports from the year before this one. Cosine similarity
                describes text resemblance, not a shared cause.
              </p>
              {a?.novelty?.novel && (
                <p className="callout">
                  <Tag kind="watch">Novel event</Tag> Nothing in the past year
                  closely matches this report (closest similarity{" "}
                  {a.novelty.nearest_similarity.toFixed(2)}, below{" "}
                  {a.novelty.threshold.toFixed(2)}). It may be a new kind of
                  event.
                </p>
              )}
              <ErrorNote text={matches.error} />
              {matches.loading && (
                <Loading text="Finding historical matches…" />
              )}
              {matches.data && <Matches matches={matches.data} />}
            </section>
            <section className="panel">
              <h2>Recurring themes & trend context</h2>
              {a?.themes.map((m) => (
                <Link
                  className="theme-row"
                  to={"/trends/" + m.theme_id}
                  key={m.theme_id}
                >
                  <Layers3 size={16} />
                  {m.label}
                  <span>{m.membership_score.toFixed(3)}</span>
                  <Tag
                    kind={
                      a.trend_context.find((t) => t.theme_id === m.theme_id)
                        ?.status
                    }
                  >
                    {a.trend_context.find((t) => t.theme_id === m.theme_id)
                      ?.status || "Not evaluated"}
                  </Tag>
                </Link>
              ))}
              {!ai.loading && !ai.error && !a?.themes.length && (
                <p className="muted">
                  No theme membership above the configured threshold.
                </p>
              )}
            </section>
          </div>
          <aside>
            <section className="panel ai-panel">
              <div className="section-title">
                <h2>
                  <Activity size={18} /> AI suggestions
                </h2>
                <Tag>{a?.status || "Pending"}</Tag>
              </div>
              <p className="muted">
                Independent models. Requires human review.
              </p>
              {ai.loading && <Loading text="Loading suggestions…" />}
              {a?.severity ? (
                <>
                  <div className="grade">
                    <strong>{a.severity.grade}</strong>
                    <div>
                      Suggested PSRS grade
                      <small>
                        Most likely group:{" "}
                        {BUCKET_NAMES[a.severity.bucket] || a.severity.bucket}
                      </small>
                    </div>
                  </div>
                  {a.severity.fixture && (
                    <Tag kind="watch">Synthetic fixture—not a prediction</Tag>
                  )}
                  <dl>
                    <dt>Raw triage score</dt>
                    <dd>{a.severity.triage_score_raw.toFixed(3)}</dd>
                    <dt>
                      {a.severity.fixture
                        ? "Fixture harm value"
                        : "Calibrated harm probability"}
                    </dt>
                    <dd>{pct(a.severity.harm_probability_calibrated)}</dd>
                    <dt>Priority review</dt>
                    <dd>
                      {a.severity.priority_flag ? "Suggested" : "Not flagged"}
                    </dd>
                  </dl>
                  {!!a.severity.harm_words?.length && (
                    <div className="why-flagged">
                      <h3>Why this score</h3>
                      <p className="muted">
                        Words in this report that raised the harm score most.
                        They show what the model weighed, not the cause of
                        the event.
                      </p>
                      <WordList words={a.severity.harm_words} sign="+" />
                      {!!a.severity.safe_words?.length && (
                        <>
                          <p className="muted">Words that lowered it:</p>
                          <WordList words={a.severity.safe_words} sign="−" />
                        </>
                      )}
                    </div>
                  )}
                  <details>
                    <summary>Inspect grade probabilities</summary>
                    <Distribution
                      title="Grade probabilities"
                      values={a.severity.grade_probabilities}
                    />
                  </details>
                </>
              ) : (
                !ai.loading && (
                  <p className="unavailable">
                    Severity model unavailable or pending.
                  </p>
                )
              )}
              <hr />
              <h3>Event-type suggestion</h3>
              {a?.event_type ? (
                <>
                  <b>{a.event_type.event_type_label}</b>
                  <p>
                    {pct(a.event_type.confidence)} model confidence
                    {a.event_type.fixture ? " · FIXTURE" : ""}
                  </p>
                </>
              ) : (
                !ai.loading && (
                  <p className="unavailable">
                    Event-type model unavailable or pending.
                  </p>
                )
              )}
              <ErrorNote
                text={
                  a
                    ? Object.entries(a.errors)
                        .map(([k, v]) => `${k}: ${v}`)
                        .join(" · ")
                    : ""
                }
              />
              <button
                className="secondary"
                onClick={analyze}
                disabled={analyzing || ai.loading}
              >
                {analyzing ? "Queuing…" : "Queue analysis"}
              </button>
              <details>
                <summary>Model versions & timestamp</summary>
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
              id="analyst-decision"
              tabIndex={-1}
            >
              <h2>
                <CheckCircle2 size={18} /> Analyst decision
              </h2>
              <p className="muted">
                Your decision does not overwrite the AI record.
              </p>
              {r.analyst_decisions?.map((d) => (
                <div className="saved-decision" key={d.id}>
                  <b>
                    Grade {d.grade} · {d.event_type_code}
                  </b>
                  <p>{d.note || "No note supplied"}</p>
                  <small>{new Date(d.created_at).toLocaleString()}</small>
                </div>
              ))}
              <form className="form" onSubmit={feedback} aria-busy={saving}>
                <div className="form-grid">
                  <label>
                    Confirmed grade
                    <select name="grade" required defaultValue="">
                      <option value="" disabled>
                        Select grade
                      </option>
                      {grades.map((g) => (
                        <option key={g}>{g}</option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Confirmed type
                    <select name="event_type_code" required defaultValue="">
                      <option value="" disabled>
                        Select event type
                      </option>
                      {codes.map((c) => (
                        <option key={c}>{c}</option>
                      ))}
                    </select>
                  </label>
                </div>
                <label>
                  Analyst note
                  <textarea name="note" maxLength={2000} />
                </label>
                <button disabled={saving}>
                  {saving ? "Saving decision…" : "Record analyst decision"}
                </button>
              </form>
            </section>
          </aside>
        </div>
      )}
    </>
  );
}
function Distribution({
  title,
  values,
}: {
  title: string;
  values: Record<string, number>;
}) {
  return (
    <div className="distribution">
      <h3>{title}</h3>
      {Object.entries(values).map(([label, value]) => (
        <div key={label}>
          <span>{label}</span>
          <div className="track">
            <i
              style={{
                width: `${(value / Math.max(...Object.values(values), 0.001)) * 100}%`,
              }}
            />
          </div>
          <b>{Number.isInteger(value) ? value : value.toFixed(2)}</b>
        </div>
      ))}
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
      setNotice("Rebuild queued. Refresh to check completed patterns.");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <Heading
        eyebrow="PATTERN DISCOVERY"
        title="Patterns & trends"
        description="Multi-label semantic themes with explainable, weekly trend comparisons."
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
        <p className="muted">Pattern rebuild: {health.data.rebuild.status}</p>
      )}
      <ErrorNote text={health.data?.rebuild.error || ""} />
      {notice && (
        <div className="notice" role="status">
          {notice}
        </div>
      )}
      <ThemeTrendsPanel />
      {patterns.loading && <Loading text="Loading patterns…" />}
      <div className="pattern-grid">
        {patterns.data
          ?.slice()
          .sort(patternOrder)
          .map((p) => (
            <PatternCard key={p.theme_id} pattern={p} />
          ))}
      </div>
      {patterns.data?.length === 0 && (
        <Empty text="No recurring patterns. Add and analyze reports, then rebuild." />
      )}
      <details className="panel maintenance">
        <summary>Pattern maintenance</summary>
        <p>
          Rebuild after adding reports to discover new themes. Existing theme
          membership and theme links may change.
        </p>
        <button
          className="secondary"
          disabled={
            busy ||
            health.loading ||
            ["queued", "running"].includes(health.data?.rebuild.status || "")
          }
          onClick={rebuild}
        >
          <Layers3 size={16} />
          {busy ? "Queuing rebuild…" : "Rebuild patterns"}
        </button>
      </details>
      <div className="footnote">
        Counts compare the last complete week with prior weeks, including
        zero-count weeks. Trends indicate changes in reporting, not causality.
      </div>
    </>
  );
}
function TrendDetail() {
  const { id } = useParams();
  const pattern = useLoad<Pattern>("/patterns/" + id),
    events = useLoad<{ items: Event[]; total: number }>(
      "/patterns/" + id + "/events",
    );
  const p = pattern.data;
  return (
    <>
      <Link className="back" to="/trends">
        ← All patterns
      </Link>
      <Heading
        eyebrow="RECURRING THEME"
        title={
          p?.name ||
          (pattern.error ? "Pattern unavailable" : "Loading pattern…")
        }
        description="Explore the reports behind the signal. Membership can overlap other themes."
      />
      <ErrorNote text={pattern.error || events.error} />
      {pattern.loading && <Loading text="Loading pattern…" />}
      {p && (
        <>
          <div className="detail-grid">
            <section className={"panel " + (p.trend?.status || "")}>
              <div className="section-title">
                <h2>Weekly report timeline</h2>
                <Tag kind={p.trend?.status}>{p.trend?.status}</Tag>
              </div>
              {p.trend && (
                <>
                  <Spark trend={p.trend} large />
                  <p>
                    {p.trend.current_count} events in {p.trend.period_start}–
                    {p.trend.period_end} · baseline{" "}
                    {p.trend.baseline_count.toFixed(1)} per week ·{" "}
                    {change(p.trend)}
                  </p>
                </>
              )}
              <div className="row">
                {p.keywords.map((k) => (
                  <Tag key={k}>{k}</Tag>
                ))}
              </div>
            </section>
            <section className="panel">
              <h2>Theme overview</h2>
              <dl>
                <dt>Associated reports</dt>
                <dd>{p.event_count}</dd>
                <dt>First seen</dt>
                <dd>{p.first_seen}</dd>
                <dt>Last seen</dt>
                <dd>{p.last_seen}</dd>
              </dl>
              <h3>Representative cases</h3>
              {p.representative_event_ids.map((key, i) => (
                <Link className="theme-row" key={key} to={"/events/" + key}>
                  Representative report {i + 1}
                  <ArrowUpRight size={16} />
                </Link>
              ))}
            </section>
          </div>
          <ThemeTrendsPanel themeId={id} />
          <div className="three-grid">
            <section className="panel">
              <Distribution
                title="AI event types"
                values={p.event_type_distribution}
              />
            </section>
            <section className="panel">
              <Distribution
                title="AI severity grades"
                values={p.severity_distribution}
              />
            </section>
            <section className="panel">
              <Distribution
                title="Locations"
                values={p.location_distribution}
              />
            </section>
          </div>
          <div className="section-title">
            <h2>Associated cases</h2>
            <span>{events.data?.total || 0} total · first 100 shown</span>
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
  async function search(e: React.FormEvent) {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    setError("");
    setMatches(null);
    try {
      setMatches(
        await api("/search", {
          query,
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
  const o = options.data;
  return (
    <>
      <Heading
        eyebrow="SEARCH"
        title="Search reports"
        description="Describe an event in your own words. Reports that describe something similar come first, even if they use different words."
      />
      <section className="panel search-panel">
        <form onSubmit={search} className="form" aria-busy={busy}>
          <fieldset disabled={busy}>
            <label>
              What happened?
              <textarea
                required
                minLength={3}
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  clear();
                }}
                placeholder="e.g. insulin given to the wrong patient, or: infusion pump alarm during handoff"
              />
            </label>
            <div className="filter-row">
              <label>
                Location
                <select
                  value={location}
                  onChange={(e) => {
                    setLocation(e.target.value);
                    clear();
                  }}
                >
                  <option value="">All locations</option>
                  {o?.locations.map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              </label>
              <label>
                Service
                <select
                  value={service}
                  onChange={(e) => {
                    setService(e.target.value);
                    clear();
                  }}
                >
                  <option value="">All services</option>
                  {o?.services.map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              </label>
              <label>
                From
                <input
                  type="date"
                  value={dateFrom}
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
                  value={dateTo}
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
              <button disabled={busy}>
                <Search size={16} />
                {busy ? "Searching…" : "Search"}
              </button>
            </div>
            {o?.date_min && (
              <p className="muted">
                Reports in this workspace run from {o.date_min} to {o.date_max}.
              </p>
            )}
          </fieldset>
        </form>
        <ErrorNote text={error || options.error} />
        {busy && <Loading text="Searching reports…" />}
        {matches && (
          <section aria-label="Search results">
            <div role="status">
              <h2>
                {matches.length} closest {matches.length === 1 ? "report" : "reports"}
              </h2>
            </div>
            <p className="muted">
              Closest first. A close match describes a similar event; it does
              not mean the events share a cause.
            </p>
            <Matches matches={matches} historical={false} />
          </section>
        )}
      </section>
    </>
  );
}
export function App() {
  const { pathname } = useLocation();
  const [tick, setTick] = useState(0);
  const health = useLoad<Health>("/health", tick);
  return (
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
            [ClipboardList, "Event worklist", "/worklist"],
            [BarChart3, "Patterns & trends", "/trends"],
            [Pill, "Medications", "/medications"],
            [Search, "Similar-case search", "/search"],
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
          <div>
            <span className="status-dot" />
            Local workspace
          </div>
          <p>Reports stay on this device.</p>
          <div className="project-label">
            PENN STATE HEALTH
            <br />
            <small>Capstone prototype · Unofficial</small>
          </div>
        </div>
      </aside>
      <div className="main">
        <header>
          <span>
            Hospital safety <ChevronRight size={14} /> Analyst workspace
          </span>
          <span>
            <LockKeyhole size={14} /> Local only{" "}
            <span className="avatar">SA</span>
          </span>
        </header>
        <div
          className={
            "mode-banner " +
            (health.error
              ? "connection-error"
              : health.data?.fixture_mode
                ? "fixture"
                : "")
          }
        >
          <ShieldCheck size={16} />
          {health.error
            ? "Backend unavailable. Start the local API."
            : health.loading
              ? "Checking local model status…"
              : health.data?.fixture_mode
                ? "DEVELOPMENT FIXTURES · Severity and event type are synthetic examples, not medical predictions."
                : Object.keys(health.data?.errors || {}).length
                  ? "Some local models are unavailable. Reports can still be saved and reviewed."
                  : "Local model mode · AI suggestions require analyst review."}
          <button
            className="icon-button"
            onClick={() => setTick(tick + 1)}
            aria-label="Refresh model status"
          >
            <RefreshCw size={14} />
          </button>
        </div>
        {health.data?.models.pattern.startsWith("LEXICAL") && (
          <div className="mode-banner">
            Lexical fallback active · Not MiniLM semantic embeddings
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
            <Route path="*" element={<Empty text="Page not found" />} />
          </Routes>
        </main>
      </div>
    </div>
  );
}
