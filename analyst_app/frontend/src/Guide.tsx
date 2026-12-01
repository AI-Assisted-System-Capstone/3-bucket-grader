import { Link } from "react-router-dom";
import { Download, PlayCircle } from "lucide-react";
import { Heading, useLoad } from "./main";
import { useTour } from "./Tour";

type SampleExport = { name: string; size: number };

function Step({
  n,
  title,
  children,
}: {
  n: number;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <li className="guide-step">
      <span className="guide-n">{n}</span>
      <div>
        <h3>{title}</h3>
        {children}
      </div>
    </li>
  );
}

const PAGES: [string, string, string][] = [
  ["/", "Overview", "How many reports are waiting, how many to review first, new kinds of events and rising themes."],
  ["/worklist", "Review queue", "Every report, most urgent first. Upload the day's MIDAS export here, or filter to one upload."],
  ["/worklist", "Report page", "Open any report to read it, see the AI's suggestion and the reasons, similar earlier reports, and record your decision."],
  ["/trends", "Themes & trends", "Reports grouped into areas and themes, counted by week or month. Click any number to read those reports."],
  ["/medications", "Medications", "Drugs that come up unusually often in one location or service, and a map of drugs by department."],
  ["/search", "Search reports", "Find reports by describing an event in your own words, with location, service and date filters."],
];

const WORDS: [string, React.ReactNode][] = [
  ["Review first", "The AI thinks harm is possible, or the report mentions a death or cardiac arrest. Read these first."],
  ["Review next", "Suggested grade D or higher, but below the review cutoff."],
  ["Routine", "Suggested grade C or lower and below the review cutoff."],
  ["Grade A–I", <>The harm scale used in MIDAS. <b>A–D</b>: no harm to the patient (A–B are unsafe conditions and near misses). <b>E–F</b>: temporary harm. <b>G–I</b>: permanent harm, near death or death.</>],
  ["Chance of harm", "The AI's estimate that the patient was harmed (grade E or worse)."],
  ["Why this score", "The words in the report that pushed the AI's harm score up or down."],
  ["New kind of event", "Nothing reported in the past year reads like this report."],
  ["Area and theme", "A theme is a group of reports describing the same kind of event. Areas, such as Medication or Falls, group related themes."],
  ["Spike", "A boxed number: well above the weeks or months just before it."],
  ["Reviewed", "You have recorded a decision. It does not mean the event is resolved."],
];

export function GuidePage() {
  const samples = useLoad<SampleExport[]>("/tutorial-exports");
  const { start } = useTour();
  return (
    <>
      <Heading
        eyebrow="GUIDE"
        title="How to use MIDAS"
        description="Take the guided tour, or read the short version below."
      />
      <section className="panel guide-tour">
        <div>
          <h2>Guided tour</h2>
          <p>
            About five minutes. It points out each part of the app, and you
            upload a practice file and review one report along the way.
          </p>
        </div>
        <button type="button" onClick={start}>
          <PlayCircle size={18} /> Start the guided tour
        </button>
      </section>

      <section className="panel">
        <h2>Your daily routine</h2>
        <ol className="guide-steps">
          <Step n={1} title="Upload the day's export">
            <p>
              In the <Link to="/worklist?upload=1">Review queue</Link>, choose{" "}
              <b>Upload MIDAS export</b> and pick the Excel file. Reports are
              graded in the background; ones already in the queue are skipped.
            </p>
          </Step>
          <Step n={2} title="Work down Review first">
            <p>
              The queue lists the most urgent reports at the top. Open one, read
              it, and check the AI's suggested grade and the words behind it.
            </p>
          </Step>
          <Step n={3} title="Record your decision">
            <p>
              Choose the grade and event type you think are right and press{" "}
              <b>Save decision</b>, then <b>Next report in the queue</b>. The
              AI's suggestion is kept separately.
            </p>
          </Step>
          <Step n={4} title="Look for patterns">
            <p>
              Check <Link to="/trends">Themes & trends</Link> and{" "}
              <Link to="/medications">Medications</Link> for anything rising or
              unusual. Click any number to read the reports behind it.
            </p>
          </Step>
        </ol>
      </section>

      <section className="panel">
        <h2>What each page is for</h2>
        <dl className="guide-glossary">
          {PAGES.map(([to, name, text]) => (
            <div key={name}>
              <dt>
                <Link to={to}>{name}</Link>
              </dt>
              <dd>{text}</dd>
            </div>
          ))}
        </dl>
      </section>

      <section className="panel">
        <h2>Words you'll see</h2>
        <dl className="guide-glossary">
          {WORDS.map(([word, text]) => (
            <div key={word}>
              <dt>{word}</dt>
              <dd>{text}</dd>
            </div>
          ))}
        </dl>
      </section>

      <section className="panel" data-tour="practice-files">
        <h2>Practice files</h2>
        <p className="muted">
          Sample MIDAS exports to try an upload. <b>Quick demo</b> has 20
          reports and is graded in under a minute.
        </p>
        {samples.data?.length ? (
          <div className="row">
            {samples.data.map((f) => (
              <a
                key={f.name}
                className="button secondary"
                href={"/api/tutorial-exports/" + encodeURIComponent(f.name)}
                download
                onClick={() => window.dispatchEvent(new Event("tour:downloaded"))}
              >
                <Download size={15} /> {f.name.replace(/\.xlsx$/, "")}
              </a>
            ))}
          </div>
        ) : (
          <p className="muted">No practice files here; use any MIDAS Excel export.</p>
        )}
      </section>

      <section className="panel">
        <h2>How far to trust the AI</h2>
        <p>
          Tested on a month of reports it never saw while being built, it sent
          95.5% of reports where a patient was harmed to <b>Review first</b> and
          missed none of the serious cases (grades G–I), while flagging about 1
          report in 8. It will flag some reports with no harm and can miss a
          few, so it sets the reading order; the decision is always yours.
        </p>
      </section>
    </>
  );
}
