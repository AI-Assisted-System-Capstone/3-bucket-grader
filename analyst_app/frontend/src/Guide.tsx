import { Link } from "react-router-dom";
import { Download, ShieldCheck } from "lucide-react";
import { Heading, useLoad } from "./main";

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

export function GuidePage() {
  const samples = useLoad<SampleExport[]>("/tutorial-exports");
  return (
    <>
      <Heading
        eyebrow="GUIDE"
        title="How to use this app"
        description="A ten-minute tour: the steps a safety analyst would take each morning, then what the hospital would run in practice."
      />
      <section className="panel">
        <h2>Try it yourself</h2>
        <ol className="guide-steps">
          <Step n={1} title="Download this morning's export">
            <p>
              These MIDAS exports were held back from the workspace so you can
              upload one as if it had just arrived. Each is an ordinary Excel
              file of up to 500 reports. <b>Quick demo</b> has 20 reports and
              is graded in under a minute; a full day takes about 10 minutes.
            </p>
            {samples.data?.length ? (
              <div className="row">
                {samples.data.map((f) => (
                  <a
                    key={f.name}
                    className="button secondary"
                    href={"/api/tutorial-exports/" + encodeURIComponent(f.name)}
                    download
                  >
                    <Download size={15} /> {f.name.replace(/\.xlsx$/, "")}
                  </a>
                ))}
              </div>
            ) : (
              <p className="muted">
                No sample exports in this copy; use any MIDAS Excel export.
              </p>
            )}
          </Step>
          <Step n={2} title="Upload it">
            <p>
              Open the <Link to="/worklist?upload=1">Review queue</Link>, choose{" "}
              <b>Upload MIDAS export</b> and pick the file. Each report is
              graded for harm in a minute or two; reports already in the queue
              are skipped.
            </p>
          </Step>
          <Step n={3} title="Review the top report">
            <p>
              The queue lists <b>Review first</b> reports at the top: the AI
              thinks harm is possible, or the report mentions a death or
              cardiac arrest. Open one, read what the reporter wrote, then look
              at the AI's suggested grade, chance of harm and the words behind
              it. Choose your own grade and event type and save; the AI's
              suggestion is kept separately. <b>Next report in the queue</b>{" "}
              takes you on.
            </p>
          </Step>
          <Step n={4} title="Check similar earlier reports">
            <p>
              On the same page, <b>Similar earlier reports</b> lists past
              reports describing a similar event and says why each matched
              (same medication, event type, location, shared factors). A{" "}
              <b>New kind of event</b> tag means nothing from the past year
              reads like it.
            </p>
          </Step>
          <Step n={5} title="Look for patterns">
            <p>
              <Link to="/trends">Themes &amp; trends</Link> groups similar
              reports into themes. After an upload, open{" "}
              <b>Update themes after uploading reports</b> at the bottom. Switch
              between <b>Week</b> and <b>Month</b>, filter to one location or to
              harmful events only; boxed numbers are spikes. Open a theme to see
              its reports or <b>rename</b> it.
            </p>
          </Step>
          <Step n={6} title="Medications and search">
            <p>
              <Link to="/medications">Medications</Link> shows drugs in safety
              reports by department and flags one that is unusually common in a
              department. <Link to="/search">Search reports</Link> finds reports
              from a plain description, filtered by location, service and dates.
            </p>
          </Step>
        </ol>
      </section>

      <section className="panel">
        <h2>How good is the grading?</h2>
        <p>
          On October 2024, a month the model never saw while it was built (8,312
          reports, 403 with harm): it flagged <b>95.5%</b> of harmed patients
          for review while flagging <b>12.1%</b> of reports, and flagged all 20
          serious cases (grades G–I). Reports mentioning a death or cardiac
          arrest always go to Review first, even when the model under-grades
          them.
        </p>
      </section>

      <section className="panel">
        <h2>
          <ShieldCheck size={18} /> How the hospital would run it
        </h2>
        <p>
          This online copy is a demonstration with the synthetic dataset only.
          It is not on a HIPAA-compliant host and must never hold real reports.
          In the hospital it would run like this:
        </p>
        <ul className="guide-list">
          <li>
            <b>Inside the hospital.</b> One container on a server the hospital's
            IT team manages, or in the hospital's own cloud account under its
            HIPAA Business Associate Agreement. No report leaves that network:
            every model runs on the server itself, with no outside AI service.
          </li>
          <li>
            <b>Hospital sign-on.</b> Staff sign in with their hospital account;
            roles decide who sees which units' reports. (This demo has one shared
            password instead.)
          </li>
          <li>
            <b>Data from MIDAS.</b> The daily export is uploaded as here, or
            pulled on a schedule. Only intake fields are kept; review-time
            notes are dropped.
          </li>
          <li>
            <b>Records.</b> Every upload, AI result (with the model version that
            produced it), decision and theme change is logged; the hospital's
            encryption and backups apply.
          </li>
          <li>
            <b>Trying it on real data first.</b> A separate container runs the
            model on the hospital's own past reports and returns only totals
            (counts under 11 hidden), so performance on real data can be checked
            without moving any reports.
          </li>
          <li>
            <b>Running cost.</b> One modest server (4 CPU cores, 16 GB memory);
            no GPU and no per-report fees.
          </li>
        </ul>
      </section>
    </>
  );
}
