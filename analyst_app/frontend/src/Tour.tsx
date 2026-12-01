import React, { createContext, useContext, useEffect, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";

/**
 * A guided tour: one highlighted part of the screen at a time, with a short
 * note and Back / Next. Some steps ask the user to do something (download,
 * upload, open a report, save a decision) and move on once it is done.
 * Started from the Guide page; the current step survives page changes.
 */
type Step = {
  title: string;
  body: React.ReactNode;
  /** Page to show for this step; `exact` also matches the query string. */
  route?: string;
  exact?: boolean;
  /** CSS selector of the part to highlight; none = a centred note. */
  target?: string;
  /** The step finishes itself when this window event fires… */
  waitEvent?: string;
  /** …or when the page path matches. */
  waitPath?: RegExp;
  /** Shown while waiting for the user. */
  task?: string;
};

const STEPS: Step[] = [
  {
    title: "Welcome to MIDAS",
    body: (
      <>
        This tour takes about five minutes. You will upload a practice file,
        review one report and see where to spot patterns. You can leave at any
        time and restart it from the Guide.
      </>
    ),
    route: "/",
  },
  {
    title: "Your morning at a glance",
    body: (
      <>
        <b>Review first</b> counts reports the AI thinks may involve harm, or
        that mention a death or cardiac arrest. <b>New kinds of events</b> are
        reports unlike anything from the past year. Each card opens the matching
        list.
      </>
    ),
    route: "/",
    target: "[data-tour=overview-cards]",
  },
  {
    title: "The top of the queue",
    body: (
      <>
        The reports waiting for you, most urgent first. The full list is the{" "}
        <b>Review queue</b> in the menu.
      </>
    ),
    route: "/",
    target: "[data-tour=overview-queue]",
  },
  {
    title: "Rising themes",
    body: (
      <>
        Groups of similar reports that came up more often than usual last week.
        Worth a look even when each report on its own seems minor.
      </>
    ),
    route: "/",
    target: "[data-tour=rising]",
  },
  {
    title: "Get a practice file",
    body: (
      <>
        Click the <b>Quick demo</b> file to download a small MIDAS export of 20 reports.
        It is the same kind of Excel file MIDAS produces each day.
      </>
    ),
    route: "/guide",
    target: "[data-tour=practice-files]",
    waitEvent: "tour:downloaded",
    task: "Download the Quick demo file to continue.",
  },
  {
    title: "Upload it",
    body: (
      <>
        Click <b>Choose file</b>, pick the file you just downloaded, then press{" "}
        <b>Upload and analyze</b>.
      </>
    ),
    route: "/worklist?upload=1",
    exact: true,
    target: "[data-tour=upload]",
    waitEvent: "tour:uploaded",
    task: "Upload the file to continue.",
  },
  {
    title: "The AI grades each report",
    body: (
      <>
        A counter shows progress; 20 reports take about 20 seconds. Each report
        is put in <b>Review first</b>, <b>Review next</b> or <b>Routine</b>,
        and the list is sorted so the most urgent are at the top.
      </>
    ),
    route: "/worklist",
    // The upload's progress panel, or the queue itself if the upload was skipped.
    target: "[data-tour=batch], [data-tour=queue-list]",
  },
  {
    title: "Open the top report",
    body: <>Click the report at the top of the list.</>,
    route: "/worklist",
    target: "[data-tour=queue-list] tbody tr:first-child",
    waitPath: /^\/events\//,
    task: "Open the first report to continue.",
  },
  {
    title: "Read what happened",
    body: <>The reporter's own words, exactly as submitted.</>,
    target: "[data-tour=narrative]",
  },
  {
    title: "The AI's suggestion",
    body: (
      <>
        The suggested harm grade (A–I) in words, the chance of harm, and{" "}
        <b>Why this score</b>: the words that pushed the score up or down. It is
        a starting point, not a decision.
      </>
    ),
    target: "[data-tour=ai]",
  },
  {
    title: "Record your decision",
    body: (
      <>
        Choose the grade and event type you think are right and press{" "}
        <b>Save decision</b>. The AI's suggestion is kept separately, so the two
        can be compared later.
      </>
    ),
    target: "[data-tour=decision]",
    waitEvent: "tour:decision-saved",
    task: "Save a decision to continue.",
  },
  {
    title: "Similar earlier reports",
    body: (
      <>
        Past reports describing the same kind of event, with the reason each
        matched. A <b>New kind of event</b> tag means nothing from the past year
        is close.
      </>
    ),
    target: "[data-tour=similar]",
  },
  {
    title: "Themes & trends",
    body: (
      <>
        Reports grouped into areas such as Medication or Falls. Open an area to
        see its themes, and <b>click any number</b> to read the reports behind
        it. Boxed numbers are spikes.
      </>
    ),
    route: "/trends",
    target: "[data-tour=theme-table]",
  },
  {
    title: "Medications",
    body: (
      <>
        Drugs that come up unusually often in one department, ranked. Click a
        row to read those reports.
      </>
    ),
    route: "/medications",
    target: "[data-tour=med-findings]",
  },
  {
    title: "Search reports",
    body: (
      <>
        Describe an event in your own words, such as “insulin given twice”, to
        find similar reports even when they use different words.
      </>
    ),
    route: "/search",
    target: "[data-tour=search]",
  },
  {
    title: "You're ready",
    body: (
      <>
        Each day: upload the export, work down <b>Review first</b>, record your
        decisions, then check Themes & trends. Restart this tour any time from
        the Guide.
      </>
    ),
  },
];

const KEY = "midas-tour-step";
const TourContext = createContext<{ start: () => void }>({ start: () => {} });
export const useTour = () => useContext(TourContext);

export function TourProvider({ children }: { children: React.ReactNode }) {
  const [step, setStep] = useState<number | null>(() => {
    const saved = sessionStorage.getItem(KEY);
    return saved === null ? null : Number(saved);
  });
  useEffect(() => {
    if (step === null) sessionStorage.removeItem(KEY);
    else sessionStorage.setItem(KEY, String(step));
  }, [step]);
  return (
    <TourContext.Provider value={{ start: () => setStep(0) }}>
      {children}
      {step !== null && step < STEPS.length && (
        <TourStep
          index={step}
          onBack={() => setStep(Math.max(0, step - 1))}
          onNext={() => setStep(step + 1 < STEPS.length ? step + 1 : null)}
          onEnd={() => setStep(null)}
        />
      )}
    </TourContext.Provider>
  );
}

type Box = { top: number; left: number; width: number; height: number };

function TourStep({
  index,
  onBack,
  onNext,
  onEnd,
}: {
  index: number;
  onBack: () => void;
  onNext: () => void;
  onEnd: () => void;
}) {
  const step = STEPS[index];
  const location = useLocation();
  const navigate = useNavigate();
  const [box, setBox] = useState<Box | null>(null),
    [ready, setReady] = useState(false);

  // Go to the step's page.
  useEffect(() => {
    if (!step.route) return;
    const here = location.pathname + (step.exact ? location.search : "");
    const want = step.exact ? step.route : step.route.split("?")[0];
    if (here !== want) navigate(step.route);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [index]);

  // Find the highlighted part, scroll it into view and follow it every frame.
  // The previous highlight stays put until the new part is found, so it
  // glides from one to the next; the note fades in once scrolling settles.
  useEffect(() => {
    setReady(false);
    if (!step.target) {
      setBox(null);
      const t = window.setTimeout(() => setReady(true), 120);
      return () => window.clearTimeout(t);
    }
    let frame = 0,
      current: Element | null = null,
      still = 0,
      last = "";
    // Never leave the user waiting: if the part has not appeared after two
    // seconds, show the note in the middle; it moves once the part appears.
    const fallback = window.setTimeout(() => {
      if (!current) {
        setBox(null);
        setReady(true);
      }
    }, 2000);
    const follow = () => {
      const el = document.querySelector(step.target!);
      if (el) {
        if (el !== current) {
          // A new part (or a different one, e.g. the upload's progress panel
          // replacing the list): bring it into view.
          el.scrollIntoView({ block: "center", behavior: "smooth" });
          current = el;
        }
        const r = el.getBoundingClientRect();
        const key = [r.top, r.left, r.width, r.height].map(Math.round).join();
        if (key !== last) {
          last = key;
          still = 0;
          setBox({ top: r.top, left: r.left, width: r.width, height: r.height });
        } else if (++still === 8) {
          setReady(true);
        }
      }
      frame = requestAnimationFrame(follow);
    };
    frame = requestAnimationFrame(follow);
    return () => {
      cancelAnimationFrame(frame);
      window.clearTimeout(fallback);
    };
  }, [index, step.target]);

  // Steps that finish when the user does something.
  useEffect(() => {
    if (!step.waitEvent) return;
    const done = () => onNext();
    window.addEventListener(step.waitEvent, done);
    return () => window.removeEventListener(step.waitEvent!, done);
  }, [index, step.waitEvent, onNext]);
  useEffect(() => {
    if (step.waitPath && step.waitPath.test(location.pathname)) onNext();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.pathname, index]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => e.key === "Escape" && onEnd();
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [onEnd]);

  const pad = 6;
  const card = 360;
  const viewH = window.innerHeight, viewW = window.innerWidth;
  let style: React.CSSProperties;
  let arrow = "";
  if (box && step.target) {
    const below = box.top + box.height + pad + 12;
    const fitsBelow = below + 220 < viewH;
    const left = Math.min(Math.max(12, box.left), viewW - card - 12);
    if (fitsBelow) {
      style = { top: below, left };
      arrow = "up";
    } else if (box.top - 240 > 0) {
      style = { top: box.top - pad - 12, left, transform: "translateY(-100%)" };
      arrow = "down";
    } else {
      style = { bottom: 24, right: 24 };
    }
  } else {
    style = { top: "50%", left: "50%", transform: "translate(-50%, -50%)" };
  }
  const waiting = !!(step.waitEvent || step.waitPath);
  return (
    <div className="tour-layer" aria-live="polite">
      <div
        className="tour-spotlight"
        style={
          box && step.target
            ? {
                top: box.top - pad,
                left: box.left - pad,
                width: box.width + pad * 2,
                height: box.height + pad * 2,
              }
            : { top: viewH / 2, left: viewW / 2, width: 0, height: 0, borderWidth: 0 }
        }
      />
      <div
        className={"tour-card" + (arrow ? " arrow-" + arrow : "") + (ready ? " ready" : "")}
        style={{ ...style, width: card }}
        role="dialog"
        aria-label={`Tour step ${index + 1} of ${STEPS.length}: ${step.title}`}
      >
        <div className="tour-count">
          Step {index + 1} of {STEPS.length}
        </div>
        <h3>{step.title}</h3>
        <p>{step.body}</p>
        {waiting && step.task && <p className="tour-task">{step.task}</p>}

        <div className="tour-actions">
          <button type="button" className="link-button" onClick={onEnd}>
            End tour
          </button>
          <span>
            {index > 0 && (
              <button type="button" className="secondary compact" onClick={onBack}>
                Back
              </button>
            )}
            <button
              type="button"
              className="compact"
              onClick={() => {
                // Skipping "open a report" opens the top one, so the steps
                // about the report page still have a report to point at.
                if (step.waitPath && !step.waitPath.test(location.pathname)) {
                  const link = document.querySelector(
                    `${step.target} a[href^="/events/"], [data-tour=queue-list] a[href^="/events/"]`,
                  );
                  const href = link?.getAttribute("href");
                  if (href) return navigate(href);
                }
                onNext();
              }}
            >
              {index === STEPS.length - 1 ? "Finish" : waiting ? "Skip this step" : "Next"}
            </button>
          </span>
        </div>
      </div>
    </div>
  );
}
