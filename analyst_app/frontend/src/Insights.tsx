import { useState } from "react";
import { Link } from "react-router-dom";
import type { FilterOptions, MedicationTable, ThemeTrends } from "./types";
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

/** Theme counts per week or month, with filters; used on the trends page and a theme's page. */
export function ThemeTrendsPanel({
  themeId = "",
  limit = 12,
}: {
  themeId?: string;
  limit?: number;
}) {
  const [period, setPeriod] = useState("week"),
    [location, setLocation] = useState(""),
    [service, setService] = useState(""),
    [severity, setSeverity] = useState(""),
    [showAll, setShowAll] = useState(false);
  const options = useLoad<FilterOptions>("/filters");
  const data = useLoad<ThemeTrends>(
    "/theme-trends?" +
      query({ period, location, service, severity, theme_id: themeId }),
    0,
    true,
  );
  const d = data.data;
  const rows = d ? (showAll ? d.themes : d.themes.slice(0, limit)) : [];
  const max = Math.max(1, ...rows.flatMap((r) => r.counts));
  const spiking = d?.themes.filter((r) => r.spikes.length).length || 0;
  const spikeIdx = d ? d.themes.flatMap((r) => r.spikes) : [];
  const spikeRange = spikeIdx.length
    ? [Math.min(...spikeIdx), Math.max(...spikeIdx)]
        .map((i) => label(d!.periods[i], period))
        .filter((v, i, all) => all.indexOf(v) === i)
        .join(" – ")
    : "";
  return (
    <section className="panel">
      <div className="section-title">
        <h2>{themeId ? "Reports over time" : "Themes over time"}</h2>
        {!themeId && !!spiking && (
          <Tag kind="watch">
            {spiking} {spiking === 1 ? "theme has" : "themes have"} a spike ·{" "}
            {spikeRange}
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
            {themeId ? "" : `${d.report_count} reports. `}Each number is how
            many reports in that {period} belong to the theme. A{" "}
            <b className="spike-word">boxed number</b> is a spike: well above
            the {period}s just before it.
          </p>
          <div className="trend-table-wrap">
            <table className="trend-table">
              <thead>
                <tr>
                  <th scope="col">{themeId ? "" : "Theme"}</th>
                  {d.periods.map((p) => (
                    <th scope="col" key={p}>
                      {label(p, period)}
                    </th>
                  ))}
                  <th scope="col">Total</th>
                </tr>
              </thead>
              <tbody>
                {!themeId && (
                  <tr>
                    <th scope="row">All reports</th>
                    {d.overall.map((c, i) => (
                      <td key={i}>{c}</td>
                    ))}
                    <td>{d.report_count}</td>
                  </tr>
                )}
                {!themeId && d.unthemed?.some(Boolean) && (
                  <tr className="muted">
                    <th scope="row" title="Reports not close to any theme yet. Newer reports often are until themes are updated.">
                      Not in any theme yet
                    </th>
                    {d.unthemed.map((c, i) => (
                      <td key={i}>{c || ""}</td>
                    ))}
                    <td>{d.unthemed.reduce((a, b) => a + b, 0)}</td>
                  </tr>
                )}
                {rows.map((r) => (
                  <tr key={r.theme_id}>
                    <th scope="row">
                      {themeId ? (
                        "This theme"
                      ) : (
                        <Link to={"/trends/" + r.theme_id}>{r.name}</Link>
                      )}
                    </th>
                    {r.counts.map((c, i) => {
                      const spike = r.spikes.includes(i);
                      return (
                        <td
                          key={i}
                          className={"cell" + (spike ? " spike" : "")}
                          title={
                            spike
                              ? `Spike: ${c} reports, well above the ${period}s before`
                              : `${c} reports`
                          }
                        >
                          <span style={{ background: shade(c, max) }}>
                            {c || ""}
                          </span>
                        </td>
                      );
                    })}
                    <td>{r.total}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {!themeId && d.themes.length > limit && (
            <button
              className="secondary compact"
              onClick={() => setShowAll(!showAll)}
            >
              {showAll
                ? `Show top ${limit} themes`
                : `Show all ${d.themes.length} themes`}
            </button>
          )}
        </>
      )}
    </section>
  );
}

export function MedicationsPage() {
  const [group, setGroup] = useState("location"),
    [severity, setSeverity] = useState(""),
    [onlyFlagged, setOnlyFlagged] = useState(true);
  const data = useLoad<MedicationTable>(
    "/medications?" + query({ group, severity }),
    0,
    true,
  );
  const d = data.data;
  const departments =
    d?.departments.filter(
      (x) => !onlyFlagged || x.medications.some((m) => m.unusual),
    ) || [];
  const noun = group === "location" ? "location" : "service";
  return (
    <>
      <Heading
        eyebrow="MEDICATIONS"
        title="Medications by department"
        description="Which drugs show up in safety reports, and where a drug appears much more often than it does elsewhere."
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
          <label className="checkbox">
            <input
              type="checkbox"
              checked={onlyFlagged}
              onChange={(e) => setOnlyFlagged(e.target.checked)}
            />
            Only departments with an unusual drug
          </label>
        </div>
        <ErrorNote text={data.error} />
        {data.loading && <Loading text="Counting medications…" />}
        {d && (
          <p className="muted">
            {d.medication_report_count} medication mentions across{" "}
            {d.departments.length} {noun}s. {d.rule} This shows where to look,
            not proof of over-ordering: counts also depend on how much each unit
            orders and reports.
          </p>
        )}
      </section>
      {d && !departments.length && (
        <section className="panel">
          <p className="muted">
            {onlyFlagged
              ? `No ${noun} has an unusually common drug. Untick the box to see every ${noun}.`
              : "No reports list a medication."}
          </p>
        </section>
      )}
      {departments.map((dept) => (
        <section className="panel dept" key={dept.name}>
          <details open={dept.medications.some((m) => m.unusual)}>
            <summary>
              {dept.name}
              <span className="muted">
                {dept.report_count} medication mentions
              </span>
              {dept.medications
                .filter((m) => m.unusual)
                .map((m) => (
                  <Tag kind="watch" key={m.medication}>
                    {m.medication} {m.ratio.toFixed(1)}× usual
                  </Tag>
                ))}
            </summary>
            <table className="med-table">
              <thead>
                <tr>
                  <th scope="col">Medication</th>
                  <th scope="col" className="num">
                    Reports here
                  </th>
                  <th scope="col" className="num">
                    Share here
                  </th>
                  <th scope="col" className="num">
                    Share everywhere
                  </th>
                  <th scope="col" className="num">
                    Of these, AI suggests harm
                  </th>
                  <th scope="col"></th>
                </tr>
              </thead>
              <tbody>
                {dept.medications.slice(0, 8).map((m) => (
                  <tr key={m.medication}>
                    <td>{m.medication}</td>
                    <td className="num">{m.count}</td>
                    <td className="num">{sharePct(m.share)}</td>
                    <td className="num">{sharePct(m.overall_share)}</td>
                    <td className="num">{m.harm_count}</td>
                    <td>
                      {m.unusual && (
                        <Tag kind="watch">
                          {m.ratio.toFixed(1)}× its usual share
                        </Tag>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {dept.medications.length > 8 && (
              <p className="muted">
                and {dept.medications.length - 8} more drugs with fewer reports
              </p>
            )}
          </details>
        </section>
      ))}
    </>
  );
}
