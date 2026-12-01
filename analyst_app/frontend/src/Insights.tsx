import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, ChevronDown, ChevronRight, X } from "lucide-react";
import { drugName, properName, themeName } from "./format";
import type { CellReport, FilterOptions, MedicationTable, Pattern, ThemeTrends } from "./types";
import { gradeText } from "./labels";
import { ErrorNote, Heading, Loading, Tag, useLoad } from "./main";

const SEVERITY_OPTIONS: [string, string][] = [
  ["", "All reports"],
  ["harm", "Any harm (E–I)"],
  ["serious", "Serious harm (G–I)"],
  ["some", "Temporary harm (E–F)"],
  ["none", "No harm (A–D)"],
];

function query(values: Record<string, string>) {
  const q = new URLSearchParams();
  Object.entries(values).forEach(([k, v]) => v && q.set(k, v));
  return q.toString();
}

function label(start: string, period: string) {
  const d = new Date(start + "T00:00:00");
  return period === "month"
    ? d.toLocaleDateString(undefined, { month: "short", year: "numeric" })
    : d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function Segmented({
  value,
  options,
  onChange,
  name,
}: {
  value: string;
  options: [string, string][];
  onChange: (v: string) => void;
  name: string;
}) {
  return (
    <div className="segmented" role="group" aria-label={name}>
      {options.map(([v, text]) => (
        <button
          type="button"
          key={v}
          aria-pressed={value === v}
          onClick={() => onChange(v)}
        >
          {text}
        </button>
      ))}
    </div>
  );
}

const sharePct = (v: number) =>
  v > 0 && v < 0.01 ? "<1%" : `${Math.round(v * 100)}%`;

function shade(count: number, max: number) {
  if (!count) return "transparent";
  const strength = 0.12 + 0.6 * (count / Math.max(max, 1));
  return `rgba(18, 102, 116, ${strength.toFixed(2)})`;
}

/** Background and text colour for a count cell, readable at every shade:
 * white text on the darker cells; spikes get a light amber background. */
function cellStyle(count: number, max: number, spike = false): React.CSSProperties {
  if (spike) return { background: "var(--amber-bg)", color: "var(--amber)" };
  const dark = 0.12 + 0.6 * (count / Math.max(max, 1)) >= 0.58;
  return { background: shade(count, max), color: dark ? "#fff" : "var(--ink)" };
}

type CellPick = {
  title: string;
  start: string;
  count: number;
  params: Record<string, string>;
};

/** A pop-up list of reports, each linking to its report page. */
export function ReportsPopup({
  title,
  subtitle,
  path,
  onClose,
}: {
  title: string;
  subtitle: string;
  path: string;
  onClose: () => void;
}) {
  const data = useLoad<{ total: number; items: CellReport[] }>(path);
  useEffect(() => {
    const close = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [onClose]);
  return (
    <div className="popup-backdrop" onClick={onClose}>
      <div
        className="popup"
        role="dialog"
        aria-modal="true"
        aria-label={title}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="popup-head">
          <div>
            <h3>{title}</h3>
            <p className="muted">{subtitle}</p>
          </div>
          <button className="icon-button" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </div>
        <ErrorNote text={data.error} />
        {data.loading && <Loading text="Finding the reports…" />}
        {data.data && (
          <ol className="popup-list">
            {data.data.items.map((r) => (
              <li key={r.id}>
                <Link className="popup-card" to={"/events/" + r.id}>
                  <div className="popup-row">
                    <span className="popup-id">{r.event_id}</span>
                    {r.priority && <Tag kind="watch">Review first</Tag>}
                    <span className="popup-open">
                      Open report <ArrowRight size={14} />
                    </span>
                  </div>
                  <div className="popup-meta">
                    {r.event_date} · {r.location_name} · AI grade{" "}
                    {gradeText(r.grade)}
                  </div>
                  <p>{r.snippet}</p>
                </Link>
              </li>
            ))}
          </ol>
        )}
        {data.data && data.data.total > data.data.items.length && (
          <p className="muted">
            Showing the first {data.data.items.length} of {data.data.total}.
          </p>
        )}
      </div>
    </div>
  );
}

/** The reports behind one number in the themes table. */
function CellReports({
  pick,
  period,
  filters,
  onClose,
}: {
  pick: CellPick;
  period: string;
  filters: Record<string, string>;
  onClose: () => void;
}) {
  const when =
    period === "month"
      ? label(pick.start, period)
      : "week of " + label(pick.start, period);
  const active = [
    filters.location,
    filters.service,
    SEVERITY_OPTIONS.find(([v]) => v === filters.severity && v)?.[1],
  ].filter(Boolean);
  return (
    <ReportsPopup
      title={pick.title}
      subtitle={
        `${when} · ${pick.count} ${pick.count === 1 ? "report" : "reports"}` +
        (active.length ? " · " + active.join(" · ") : "")
      }
      path={
        "/theme-trends/reports?" +
        query({ period, start: pick.start, ...filters, ...pick.params })
      }
      onClose={onClose}
    />
  );
}

function Cells({
  counts,
  spikes,
  max,
  period,
  periods,
  onPick,
}: {
  counts: number[];
  spikes: number[];
  max: number;
  period: string;
  periods: string[];
  onPick: (start: string, count: number) => void;
}) {
  return (
    <>
      {counts.map((c, i) => {
        const spike = spikes.includes(i);
        return (
          <td key={i} className={"cell" + (spike ? " spike" : "")}>
            {c > 0 && (
              <button
                type="button"
                className="cell-button"
                style={cellStyle(c, max, spike)}
                onClick={() => onPick(periods[i], c)}
                title={
                  (spike
                    ? `Spike: ${c} reports, well above the ${period}s before. `
                    : `${c} ${c === 1 ? "report" : "reports"}. `) +
                  "Click to see them."
                }
              >
                {c.toLocaleString()}
              </button>
            )}
          </td>
        );
      })}
    </>
  );
}

const AREA_THEMES_SHOWN = 8;

/** Theme counts per week or month, with filters; used on the trends page and a theme's page. */
export function ThemeTrendsPanel({ themeId = "" }: { themeId?: string; limit?: number }) {
  const [period, setPeriod] = useState("week"),
    [location, setLocation] = useState(""),
    [service, setService] = useState(""),
    [severity, setSeverity] = useState(""),
    [open, setOpen] = useState<Record<string, boolean>>({}),
    [full, setFull] = useState<Record<string, boolean>>({}),
    [pick, setPick] = useState<CellPick | null>(null);
  const options = useLoad<FilterOptions>("/filters");
  const data = useLoad<ThemeTrends>(
    "/theme-trends?" +
      query({ period, location, service, severity, theme_id: themeId }),
    0,
    true,
  );
  const d = data.data;
  const areas = d?.areas || [];
  const max = Math.max(1, ...(themeId ? d?.themes || [] : areas).flatMap((r) => r.counts));
  const themeMax = Math.max(1, ...(d?.themes || []).flatMap((r) => r.counts));
  const anyOpen = areas.some((a) => open[a.area]);
  const spiking = areas.filter((a) => a.spikes.length).length;
  const filters = { location, service, severity };
  const choose = (title: string, params: Record<string, string>) => (start: string, count: number) =>
    setPick({ title, start, count, params });
  return (
    <section className="panel" data-tour="theme-table">
      <div className="section-title">
        <h2>{themeId ? "Reports over time" : "Themes over time"}</h2>
        {!themeId && !!spiking && (
          <Tag kind="watch">
            {spiking} {spiking === 1 ? "area has" : "areas have"} a spike
          </Tag>
        )}
      </div>
      <div className="filter-row">
        <label>
          Group by
          <Segmented
            name="Group by"
            value={period}
            onChange={setPeriod}
            options={[
              ["week", "Week"],
              ["month", "Month"],
            ]}
          />
        </label>
        <label>
          Location
          <select value={location} className={location ? "is-set" : undefined} onChange={(e) => setLocation(e.target.value)}>
            <option value="">All locations</option>
            {options.data?.locations.map((v) => (
              <option key={v} value={v}>{properName(v)}</option>
            ))}
          </select>
        </label>
        <label>
          Service
          <select value={service} className={service ? "is-set" : undefined} onChange={(e) => setService(e.target.value)}>
            <option value="">All services</option>
            {options.data?.services.map((v) => (
              <option key={v} value={v}>{properName(v)}</option>
            ))}
          </select>
        </label>
        <label>
          AI-suggested harm
          <select value={severity} className={severity ? "is-set" : undefined} onChange={(e) => setSeverity(e.target.value)}>
            {SEVERITY_OPTIONS.map(([v, text]) => (
              <option key={v} value={v}>
                {text}
              </option>
            ))}
          </select>
        </label>
        <button
          type="button"
          className="secondary compact clear-filters"
          disabled={!location && !service && !severity}
          onClick={() => {
            setLocation("");
            setService("");
            setSeverity("");
          }}
        >
          Clear filters
        </button>
      </div>
      <ErrorNote text={data.error || options.error} />
      {data.loading && <Loading text="Counting reports…" />}
      {d && !d.report_count && (
        <div className="result-note" role="status">
          <b>No reports match these filters.</b>
          <button
            type="button"
            className="secondary compact"
            onClick={() => {
              setLocation("");
              setService("");
              setSeverity("");
            }}
          >
            Clear filters
          </button>
        </div>
      )}
      {d && !!d.report_count && (
        <>
          <p className="muted">
            {themeId
              ? `Each number is how many of this theme's reports came in that ${period}. `
              : `Each number is how many reports came in that ${period}. `}
            <b>Click a number to see those reports.</b> A{" "}
            <b className="spike-word">boxed number</b> is a spike: well above
            the {period}s just before it.
          </p>
          <div className="trend-table-wrap">
            <table className="trend-table">
              <thead>
                <tr>
                  <th scope="col">
                    {themeId ? (
                      ""
                    ) : (
                      <span className="area-head">
                        Area / theme
                        <button
                          type="button"
                          className="link-button"
                          onClick={() =>
                            setOpen(anyOpen ? {} : Object.fromEntries(areas.map((a) => [a.area, true])))
                          }
                        >
                          {anyOpen ? "Close all" : "Open all"}
                        </button>
                      </span>
                    )}
                  </th>
                  {d.periods.map((p) => (
                    <th scope="col" key={p}>
                      {label(p, period)}
                    </th>
                  ))}
                  <th scope="col">Total</th>
                </tr>
              </thead>
              <tbody>
                {themeId &&
                  d.themes.map((r) => (
                    <tr key={r.theme_id}>
                      <th scope="row">This theme</th>
                      <Cells
                        counts={r.counts}
                        spikes={r.spikes}
                        max={themeMax}
                        period={period}
                        periods={d.periods}
                        onPick={choose(themeName(r.name), { theme_id: r.theme_id })}
                      />
                      <td>{r.total.toLocaleString()}</td>
                    </tr>
                  ))}
                {!themeId && (
                  <tr className="total-row">
                    <th scope="row">All reports</th>
                    <Cells
                      counts={d.overall}
                      spikes={[]}
                      max={Infinity}
                      period={period}
                      periods={d.periods}
                      onPick={choose("All reports", { row: "all" })}
                    />
                    <td>{d.report_count.toLocaleString()}</td>
                  </tr>
                )}
                {!themeId &&
                  areas.map((a) => {
                    const themes = d.themes.filter((t) => t.area === a.area);
                    const shown = full[a.area] ? themes : themes.slice(0, AREA_THEMES_SHOWN);
                    return (
                      <React.Fragment key={a.area}>
                        <tr className="area-row">
                          <th scope="row">
                            <button
                              type="button"
                              className="area-toggle"
                              aria-expanded={!!open[a.area]}
                              onClick={() => setOpen({ ...open, [a.area]: !open[a.area] })}
                            >
                              {open[a.area] ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
                              {a.area}
                              <small>
                                {a.theme_count} {a.theme_count === 1 ? "theme" : "themes"}
                              </small>
                            </button>
                          </th>
                          <Cells
                            counts={a.counts}
                            spikes={a.spikes}
                            max={max}
                            period={period}
                            periods={d.periods}
                            onPick={choose(a.area, { area: a.area })}
                          />
                          <td>{a.total.toLocaleString()}</td>
                        </tr>
                        {open[a.area] &&
                          shown.map((r) => (
                            <tr key={r.theme_id} className="area-theme-row">
                              <th scope="row">
                                <Link to={"/trends/" + r.theme_id}>{themeName(r.name)}</Link>
                                {r.example && <small className="theme-example">e.g. “{r.example}”</small>}
                              </th>
                              <Cells
                                counts={r.counts}
                                spikes={r.spikes}
                                max={themeMax}
                                period={period}
                                periods={d.periods}
                                onPick={choose(themeName(r.name), { theme_id: r.theme_id })}
                              />
                              <td>{r.total.toLocaleString()}</td>
                            </tr>
                          ))}
                        {open[a.area] && themes.length > AREA_THEMES_SHOWN && (
                          <tr className="area-theme-row">
                            <th scope="row">
                              <button
                                type="button"
                                className="link-button"
                                onClick={() => setFull({ ...full, [a.area]: !full[a.area] })}
                              >
                                {full[a.area]
                                  ? "Show fewer"
                                  : `Show all ${themes.length} themes in ${a.area}`}
                              </button>
                            </th>
                            <td colSpan={d.periods.length + 1} />
                          </tr>
                        )}
                      </React.Fragment>
                    );
                  })}
                {!themeId && d.unthemed?.some(Boolean) && (
                  <tr className="muted">
                    <th scope="row" title="Reports not close to any theme yet. Newer reports often are until themes are updated.">
                      Not in any theme yet
                    </th>
                    <Cells
                      counts={d.unthemed}
                      spikes={[]}
                      max={Infinity}
                      period={period}
                      periods={d.periods}
                      onPick={choose("Not in any theme yet", { row: "unthemed" })}
                    />
                    <td>{d.unthemed.reduce((a, b) => a + b, 0)}</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </>
      )}
      {pick && (
        <CellReports
          pick={pick}
          period={period}
          filters={filters}
          onClose={() => setPick(null)}
        />
      )}
    </section>
  );
}

type MedPick = { medication: string; department: string; count: number };

const MAP_DRUGS = 10;
const MAP_DEPARTMENTS = 15;

export function MedicationsPage() {
  const [group, setGroup] = useState("location"),
    [severity, setSeverity] = useState(""),
    [allFindings, setAllFindings] = useState(false),
    [search, setSearch] = useState(""),
    [moreDepts, setMoreDepts] = useState(false),
    [pick, setPick] = useState<MedPick | null>(null);
  const data = useLoad<MedicationTable>(
    "/medications?" + query({ group, severity }),
    0,
    true,
  );
  const d = data.data;
  const noun = group === "location" ? "location" : "service";
  const findings = (d?.departments || [])
    .flatMap((dept) =>
      dept.medications.filter((m) => m.unusual).map((m) => ({ ...m, department: dept.name })),
    )
    .sort((a, b) => b.count * Math.log(b.ratio) - a.count * Math.log(a.ratio));
  const shownFindings = allFindings ? findings : findings.slice(0, 10);
  const drugs = (d?.overall || []).slice(0, MAP_DRUGS).map((o) => o.medication);
  const matching = (d?.departments || [])
    .filter((x) => !search || x.name.toLowerCase().includes(search.toLowerCase()))
    .sort((a, b) => b.report_count - a.report_count);
  const depts = moreDepts || search ? matching.slice(0, 60) : matching.slice(0, MAP_DEPARTMENTS);
  const cellMax = Math.max(
    1,
    ...depts.flatMap((x) => x.medications.filter((m) => drugs.includes(m.medication)).map((m) => m.count)),
  );
  const harmWord = SEVERITY_OPTIONS.find(([v]) => v === severity && v)?.[1];
  return (
    <>
      <Heading
        title="Medications by department"
        description="Which drugs come up in safety reports, and where a drug comes up much more often than elsewhere. Click any number to read those reports."
      />
      <section className="panel">
        <div className="filter-row">
          <label>
            Department means
            <Segmented
              name="Department means"
              value={group}
              onChange={setGroup}
              options={[
                ["location", "Location"],
                ["service", "Service"],
              ]}
            />
          </label>
          <label>
            AI-suggested harm
            <select value={severity} className={severity ? "is-set" : undefined} onChange={(e) => setSeverity(e.target.value)}>
              {SEVERITY_OPTIONS.map(([v, text]) => (
                <option key={v} value={v}>
                  {text}
                </option>
              ))}
            </select>
          </label>
        </div>
        <ErrorNote text={data.error} />
        {data.loading && <Loading text="Counting medications…" />}
        {d && (
          <p className="muted">
            {d.medication_report_count.toLocaleString()} medication mentions across{" "}
            {d.departments.length} {noun}s{harmWord ? ` (${harmWord})` : ""}.
          </p>
        )}
      </section>

      {d && (
        <section className="panel" data-tour="med-findings">
          <div className="section-title">
            <h2>What stands out</h2>
            <span className="muted">{findings.length} findings</span>
          </div>
          <p className="muted">
            Drugs that make up a much larger share of a {noun}'s medication
            reports than they do across the hospital (at least twice the
            hospital-wide share, with 3 or more reports). This shows where to
            look, not proof of a problem: counts also depend on how much each
            unit orders and reports. Click a row to read the reports.
          </p>
          {!findings.length ? (
            <div className="result-note" role="status">
              <b>
                No drug is unusually common in any {noun}
                {harmWord ? ` for ${harmWord.toLowerCase()}` : ""}.
              </b>
              {severity && (
                <button type="button" className="secondary compact" onClick={() => setSeverity("")}>
                  Show all reports
                </button>
              )}
            </div>
          ) : (
            <table className="med-table findings">
              <thead>
                <tr>
                  <th scope="col">Drug</th>
                  <th scope="col">{noun === "location" ? "Location" : "Service"}</th>
                  <th scope="col" className="num">Reports</th>
                  <th scope="col" className="num" title={`Share of all medication mentions in this ${noun}'s reports`}>
                    Share in this {noun}
                  </th>
                  <th scope="col" className="num" title="Share of all medication mentions across the hospital">
                    Hospital-wide share
                  </th>
                  <th scope="col" className="num" title="Share in this department divided by the hospital-wide share">
                    Times more common
                  </th>
                  <th scope="col" className="num" title="Reports the AI grades E–I">
                    AI-suggested harm
                  </th>
                </tr>
              </thead>
              <tbody>
                {shownFindings.map((f) => (
                  <tr
                    key={f.department + f.medication}
                    className="clickable"
                    tabIndex={0}
                    onClick={() => setPick({ medication: f.medication, department: f.department, count: f.count })}
                    onKeyDown={(e) =>
                      e.key === "Enter" &&
                      setPick({ medication: f.medication, department: f.department, count: f.count })
                    }
                  >
                    <td><b>{drugName(f.medication)}</b></td>
                    <td>{properName(f.department)}</td>
                    <td className="num">{f.count}</td>
                    <td className="num">{sharePct(f.share)}</td>
                    <td className="num">{sharePct(f.overall_share)}</td>
                    <td className="num"><b className="ratio">{f.ratio.toFixed(1)}×</b></td>
                    <td className="num">{f.harm_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {findings.length > 10 && (
            <button className="secondary compact" onClick={() => setAllFindings(!allFindings)}>
              {allFindings ? "Show top 10" : `Show all ${findings.length}`}
            </button>
          )}
        </section>
      )}

      {d && !!drugs.length && (
        <section className="panel">
          <div className="section-title">
            <h2>Drugs by {noun}</h2>
            <label className="inline-search">
              <span className="sr-only">Find a {noun}</span>
              <input
                type="search"
                placeholder={`Find a ${noun}…`}
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </label>
          </div>
          <p className="muted">
            The {MAP_DRUGS} drugs mentioned most, in the {noun}s with the most
            medication reports. Darker means more reports;{" "}
            <b className="spike-word">boxed</b> means unusually common there.
          </p>
          <div className="trend-table-wrap">
            <table className="trend-table med-map">
              <thead>
                <tr>
                  <th scope="col">{noun === "location" ? "Location" : "Service"}</th>
                  {drugs.map((m) => (
                    <th scope="col" key={m} className="drug-col">
                      <span>{drugName(m)}</span>
                    </th>
                  ))}
                  <th scope="col">All drugs</th>
                </tr>
              </thead>
              <tbody>
                <tr className="total-row">
                  <th scope="row">All {noun}s</th>
                  {drugs.map((m) => {
                    const c = d.overall.find((o) => o.medication === m)?.count || 0;
                    return (
                      <td key={m} className="cell">
                        <button
                          type="button"
                          className="cell-button"
                          onClick={() => setPick({ medication: m, department: "", count: c })}
                          title={`${c} reports mention ${m}. Click to see them.`}
                        >
                          {c}
                        </button>
                      </td>
                    );
                  })}
                  <td>{d.medication_report_count.toLocaleString()}</td>
                </tr>
                {depts.map((dept) => (
                  <tr key={dept.name}>
                    <th scope="row">{properName(dept.name)}</th>
                    {drugs.map((m) => {
                      const row = dept.medications.find((x) => x.medication === m);
                      const c = row?.count || 0;
                      return (
                        <td key={m} className={"cell" + (row?.unusual ? " spike" : "")}>
                          {c > 0 && (
                            <button
                              type="button"
                              className="cell-button"
                              style={cellStyle(c, cellMax, !!row?.unusual)}
                              onClick={() => setPick({ medication: m, department: dept.name, count: c })}
                              title={
                                `${c} reports mention ${m} in ${dept.name}` +
                                (row?.unusual ? ` (${row.ratio.toFixed(1)}× its usual share)` : "") +
                                ". Click to see them."
                              }
                            >
                              {c}
                            </button>
                          )}
                        </td>
                      );
                    })}
                    <td>{dept.report_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {!search && matching.length > MAP_DEPARTMENTS && (
            <button className="secondary compact" onClick={() => setMoreDepts(!moreDepts)}>
              {moreDepts ? `Show top ${MAP_DEPARTMENTS}` : `Show more ${noun}s`}
            </button>
          )}
          {search && !matching.length && (
            <div className="result-note" role="status">
              <b>No {noun} matches “{search}”.</b>
              <button type="button" className="secondary compact" onClick={() => setSearch("")}>
                Clear search
              </button>
            </div>
          )}
        </section>
      )}
      {pick && (
        <ReportsPopup
          title={pick.department ? `${drugName(pick.medication)} in ${properName(pick.department)}` : drugName(pick.medication)}
          subtitle={`${pick.count} ${pick.count === 1 ? "report" : "reports"}` + (harmWord ? ` · ${harmWord}` : "")}
          path={
            "/medications/reports?" +
            query({ medication: pick.medication, department: pick.department, group, severity })
          }
          onClose={() => setPick(null)}
        />
      )}
    </>
  );
}

/** Themes that came up more than usual last week, biggest jump first, each
 * with usual vs last week drawn as two dots and a link to those reports. */
export function RisingBriefing({
  patterns,
  compact = false,
}: {
  patterns: Pattern[];
  compact?: boolean;
}) {
  const [showAll, setShowAll] = useState(false),
    [pick, setPick] = useState<Pattern | null>(null);
  const rising = patterns
    .filter((p) => p.trend && p.trend.status !== "stable" && p.trend.current_count > p.trend.baseline_count)
    .sort(
      (a, b) =>
        b.trend!.current_count - b.trend!.baseline_count - (a.trend!.current_count - a.trend!.baseline_count),
    );
  const limit = compact ? 3 : 6;
  const shown = showAll ? rising : rising.slice(0, limit);
  const scale = Math.max(1, ...shown.map((p) => p.trend!.current_count));
  const t0 = rising[0]?.trend;
  const week = t0
    ? `${label(t0.period_start, "week")} – ${label(t0.period_end, "week")}`
    : "";
  if (!rising.length)
    return (
      <div className="result-note" role="status">
        <b>No theme came up more than usual last week.</b>
      </div>
    );
  return (
    <div className={"rising" + (compact ? " compact" : "")}>
      {!compact && (
        <p className="rising-lead">
          Week of <b>{week}</b>: <b>{rising.length}</b> of {patterns.length.toLocaleString()} themes
          came up more often than usual. Biggest jumps first.
        </p>
      )}
      <div className="rising-legend" aria-hidden="true">
        <span><i className="dot usual" /> Usual week</span>
        <span><i className="dot now" /> Last week</span>
      </div>
      <ol className="rising-list">
        {shown.map((p) => {
          const t = p.trend!;
          const extra = t.current_count - t.baseline_count;
          const pctUp = t.baseline_count ? Math.round((extra / t.baseline_count) * 100) : null;
          const usualAt = (t.baseline_count / scale) * 100;
          const nowAt = (t.current_count / scale) * 100;
          return (
            <li key={p.theme_id} className="rising-row">
              <div className="rising-name">
                <small>{p.area || "Theme"}</small>
                <Link to={"/trends/" + p.theme_id}>{themeName(p.name)}</Link>
                {t.status === "emerging" && <Tag kind="watch">Rising fast</Tag>}
                {!compact && p.example && <em>“{p.example}”</em>}
              </div>
              <div
                className="rising-plot"
                title={`Usually about ${t.baseline_count.toFixed(1)} a week; ${t.current_count} last week`}
              >
                <span className="rising-track" />
                <span className="rising-gap" style={{ left: usualAt + "%", width: nowAt - usualAt + "%" }} />
                <i className="dot usual" style={{ left: usualAt + "%" }} />
                <i className="dot now" style={{ left: nowAt + "%" }} />
                <span className="rising-nums">
                  Usually {Math.round(t.baseline_count)} → <b>{t.current_count}</b>
                </span>
              </div>
              <div className="rising-change">
                <b>+{Math.round(extra)}</b>
                <small>{pctUp != null ? `+${pctUp}%` : "new"}</small>
              </div>
              {!compact && (
                <button type="button" className="secondary compact" onClick={() => setPick(p)}>
                  See the {t.current_count} reports
                </button>
              )}
            </li>
          );
        })}
      </ol>
      {!compact && rising.length > limit && (
        <button type="button" className="secondary compact" onClick={() => setShowAll(!showAll)}>
          {showAll ? `Show top ${limit}` : `Show all ${rising.length} rising themes`}
        </button>
      )}
      {pick && (
        <ReportsPopup
          title={themeName(pick.name)}
          subtitle={`week of ${label(pick.trend!.period_start, "week")} · usually about ${Math.round(pick.trend!.baseline_count)} a week`}
          path={
            "/theme-trends/reports?" +
            query({ period: "week", start: pick.trend!.period_start, theme_id: pick.theme_id })
          }
          onClose={() => setPick(null)}
        />
      )}
    </div>
  );
}
