import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, ChevronDown, ChevronRight, X } from "lucide-react";
import type { CellReport, FilterOptions, MedicationTable, ThemeTrends } from "./types";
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
                style={{ background: shade(c, max) }}
                onClick={() => onPick(periods[i], c)}
                title={
                  (spike
                    ? `Spike: ${c} reports, well above the ${period}s before. `
                    : `${c} ${c === 1 ? "report" : "reports"}. `) +
                  "Click to see them."
                }
              >
                {c}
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
          <select value={location} onChange={(e) => setLocation(e.target.value)}>
            <option value="">All locations</option>
            {options.data?.locations.map((v) => (
              <option key={v}>{v}</option>
            ))}
          </select>
        </label>
        <label>
          Service
          <select value={service} onChange={(e) => setService(e.target.value)}>
            <option value="">All services</option>
            {options.data?.services.map((v) => (
              <option key={v}>{v}</option>
            ))}
          </select>
        </label>
        <label>
          AI-suggested harm
          <select value={severity} onChange={(e) => setSeverity(e.target.value)}>
            {SEVERITY_OPTIONS.map(([v, text]) => (
              <option key={v} value={v}>
                {text}
              </option>
            ))}
          </select>
        </label>
      </div>
      <ErrorNote text={data.error || options.error} />
      {data.loading && <Loading text="Counting reports…" />}
      {d && !d.report_count && (
        <p className="muted">No reports match these filters.</p>
      )}
      {d && !!d.report_count && (
        <>
          <p className="muted">
            {themeId
              ? `Each number is how many of this theme's reports came in that ${period}. `
              : `${d.report_count} reports, grouped into areas; open an area to see its themes. Each number is how many reports came in that ${period}. `}
            <b>Click a number to see those reports.</b> A{" "}
            <b className="spike-word">boxed number</b> is a spike: well above
            the {period}s just before it.
          </p>
          {!themeId && (
            <button
              type="button"
              className="secondary compact"
              onClick={() =>
                setOpen(anyOpen ? {} : Object.fromEntries(areas.map((a) => [a.area, true])))
              }
            >
              {anyOpen ? "Close all areas" : "Open all areas"}
            </button>
          )}
          <div className="trend-table-wrap">
            <table className="trend-table">
              <thead>
                <tr>
                  <th scope="col">{themeId ? "" : "Area / theme"}</th>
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
                        onPick={choose(r.name, { theme_id: r.theme_id })}
                      />
                      <td>{r.total}</td>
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
                    <td>{d.report_count}</td>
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
                          <td>{a.total}</td>
                        </tr>
                        {open[a.area] &&
                          shown.map((r) => (
                            <tr key={r.theme_id} className="area-theme-row">
                              <th scope="row">
                                <Link to={"/trends/" + r.theme_id}>{r.name}</Link>
                                {r.example && <small className="theme-example">e.g. “{r.example}”</small>}
                              </th>
                              <Cells
                                counts={r.counts}
                                spikes={r.spikes}
                                max={themeMax}
                                period={period}
                                periods={d.periods}
                                onPick={choose(r.name, { theme_id: r.theme_id })}
                              />
                              <td>{r.total}</td>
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
        eyebrow="MEDICATIONS"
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
            <select value={severity} onChange={(e) => setSeverity(e.target.value)}>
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
            {d.medication_report_count} medication mentions across{" "}
            {d.departments.length} {noun}s{harmWord ? ` (${harmWord})` : ""}.
          </p>
        )}
      </section>

      {d && (
        <section className="panel" data-tour="med-findings">
          <div className="section-title">
            <h2>What stands out</h2>
            <span className="muted">{findings.length} unusual drug–{noun} pairs</span>
          </div>
          <p className="muted">
            A drug is listed when its share of a {noun}'s medication reports is at
            least twice its share everywhere, with 3 or more reports. It shows
            where to look, not proof of a problem: counts also depend on how much
            each unit orders and reports.
          </p>
          {!findings.length ? (
            <p className="muted">No drug is unusually common in any {noun}.</p>
          ) : (
            <table className="med-table findings">
              <thead>
                <tr>
                  <th scope="col">Drug</th>
                  <th scope="col">{noun === "location" ? "Location" : "Service"}</th>
                  <th scope="col" className="num">Reports</th>
                  <th scope="col">Share of this {noun}'s drug reports vs everywhere</th>
                  <th scope="col" className="num">AI suggests harm</th>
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
                    <td><b>{f.medication}</b></td>
                    <td>{f.department}</td>
                    <td className="num">{f.count}</td>
                    <td>
                      <div className="share-bars" title={`${sharePct(f.share)} here vs ${sharePct(f.overall_share)} everywhere`}>
                        <span className="here" style={{ width: Math.min(100, f.share * 200) + "%" }} />
                        <span className="everywhere" style={{ width: Math.min(100, f.overall_share * 200) + "%" }} />
                      </div>
                      <small>
                        {sharePct(f.share)} here vs {sharePct(f.overall_share)} everywhere ·{" "}
                        <b>{f.ratio.toFixed(1)}×</b>
                      </small>
                    </td>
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
                      <span>{m}</span>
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
                  <td>{d.medication_report_count}</td>
                </tr>
                {depts.map((dept) => (
                  <tr key={dept.name}>
                    <th scope="row">{dept.name}</th>
                    {drugs.map((m) => {
                      const row = dept.medications.find((x) => x.medication === m);
                      const c = row?.count || 0;
                      return (
                        <td key={m} className={"cell" + (row?.unusual ? " spike" : "")}>
                          {c > 0 && (
                            <button
                              type="button"
                              className="cell-button"
                              style={{ background: shade(c, cellMax) }}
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
          {search && !matching.length && <p className="muted">No {noun} matches “{search}”.</p>}
        </section>
      )}
      {pick && (
        <ReportsPopup
          title={pick.department ? `${pick.medication} in ${pick.department}` : pick.medication}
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
