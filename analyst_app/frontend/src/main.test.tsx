import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { App } from "./main";

// Authored fixtures only. No server, model, hospital input, or network required.
const record = {
  id: "test-event",
  event_id: "SYNTHETIC-UX-01",
  event_comments: "Authored synthetic scanner test report.",
  event_date: "2026-10-13",
  location_name: "Synthetic unit",
  facility: "Test campus",
  encounter_service: "",
  age_at_encounter: null,
  prescribed_medication: "",
  prescribed_dose: "",
  administered_medication: "",
  administered_dose: "",
  suspect_medication: "",
  suspect_dose: "",
};
const ai = {
  event_id: record.id,
  status: "complete",
  themes: [],
  trend_context: [],
  similar_events: [],
  errors: {},
  model_versions: {},
  created_at: "2026-10-13T12:00:00Z",
  severity: {
    grade: "E",
    bucket: "some",
    triage_score_raw: 0.65,
    harm_probability_calibrated: 0.2,
    priority_flag: true,
    fixture: true,
    grade_probabilities: { E: 0.8, A: 0.2 },
  },
  event_type: {
    event_type_label: "Medication error",
    confidence: 0.8,
    fixture: true,
  },
};
const pattern = (id: string, status: string) => ({
  theme_id: id,
  name: id + " theme",
  keywords: [],
  event_count: 3,
  location_distribution: {},
  representative_event_ids: [],
  trend: {
    status,
    current_count: 3,
    baseline_count: 1,
    percent_change: 200,
    timeline: [],
    period_end: "2026-10-11",
  },
});
let decisions: unknown[];
let fetchMock: ReturnType<typeof vi.fn>;
function response(value: unknown, status = 200) {
  return { ok: status < 400, status, json: async () => value } as Response;
}
function resolve(path: string, init?: RequestInit) {
  if (path === "/api/health")
    return {
      fixture_mode: true,
      models: { pattern: "all-MiniLM" },
      errors: {},
      rebuild: { status: "idle" },
    };
  if (path === "/api/dashboard")
    return {
      event_count: 1,
      high_priority_count: 1,
      emerging_pattern_count: 1,
      generated_at: "2026-10-13T12:00:00Z",
      fixture_mode: true,
      unreviewed_count: 1,
      reviewed_count: 0,
      priority_unreviewed_count: 1,
      analysis_issue_count: 0,
      pending_analysis_count: 0,
      review_queue: [{ ...record, ai, review_status: "unreviewed" }],
      recent_events: [{ ...record, ai, review_status: "unreviewed" }],
      patterns: [pattern("stable", "stable"), pattern("emerging", "emerging")],
    };
  if (path === "/api/patterns")
    return [pattern("stable", "stable"), pattern("emerging", "emerging")];
  if (path === "/api/batches") return [];
  if (path.startsWith("/api/events?"))
    return { total: 1, items: [{ ...record, ai }] };
  if (path === "/api/events" && init?.method === "POST") return record;
  if (path.endsWith("/feedback")) {
    decisions.push({
      id: "decision-1",
      ...JSON.parse(init!.body as string),
      created_at: "2026-10-13T12:00:00Z",
    });
    return { status: "saved" };
  }
  if (path === "/api/events/test-event")
    return { ...record, analyst_decisions: decisions };
  if (path.endsWith("/ai")) return ai;
  if (path.includes("/similar?")) return [];
  if (path === "/api/search")
    return [
      {
        event_id: record.id,
        source_event_id: record.event_id,
        similarity: 0.9,
        event_date: record.event_date,
        location_name: record.location_name,
        reasons: ["Shared factors: Barcode scanning"],
        shared_terms: ["scanner"],
      },
    ];
  if (path === "/api/patterns/rebuild") return { status: "queued" };
  if (path === "/api/filters")
    return {
      locations: ["Synthetic Unit"],
      services: ["Synthetic Service"],
      date_min: "2024-08-01",
      date_max: "2024-10-31",
    };
  throw new Error("Unexpected test route: " + path);
}
function open(route: string) {
  render(
    <MemoryRouter initialEntries={[route]}>
      <App />
    </MemoryRouter>,
  );
}
beforeEach(() => {
  decisions = [];
  vi.stubGlobal("scrollTo", vi.fn());
  fetchMock = vi.fn(async (path: string, init?: RequestInit) =>
    response(resolve(path, init)),
  );
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("analyst UX regression checks", () => {
  it("shows the signed-in reviewer in the sidebar and on the profile page", async () => {
    const me = {
      auth_enabled: true,
      user: { name: "Dana Reviewer", email: "dana@psuhealth.example", signed_in_at: 1764590000 },
      review_count: 1,
      reviews: [
        { event_id: record.id, grade: "E", event_type_code: "FALL", created_at: "2026-10-13T12:00:00Z",
          title: "2026-10-13 · Synthetic unit" },
      ],
      activity: [{ action: "Saved a decision", created_at: "2026-10-13T12:00:00Z", event_id: record.id }],
    };
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) =>
      path === "/api/me" ? response(me) : response(resolve(path, init)),
    );
    open("/profile");
    await screen.findByRole("heading", { name: "Dana Reviewer" });
    expect(screen.getByText("dana@psuhealth.example")).toBeTruthy();
    expect(screen.getByRole("link", { name: /Sign out/ }).getAttribute("href")).toBe("/auth/logout");
    expect(screen.getByRole("link", { name: "2026-10-13 · Synthetic unit" }).getAttribute("href")).toBe(
      "/events/" + record.id,
    );
    expect(screen.getByRole("link", { name: "Saved a decision" })).toBeTruthy();
    expect(document.querySelector(".profile-link")?.textContent).toMatch(/Dana Reviewer/);
  });

  it("lists all of a reviewer's reviews and finds one by its title", async () => {
    const all = [
      { event_id: "r1", title: "2024-10-01 · ICU", grade: "E", event_type_code: "FALL", created_at: "2026-10-13T12:00:00Z" },
      { event_id: "r2", title: "2024-10-02 · 4 West", grade: "C", event_type_code: "O", created_at: "2026-10-13T11:00:00Z" },
    ];
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) => {
      if (path.startsWith("/api/me/reviews")) {
        const q = new URL(path, "http://x").searchParams.get("q") || "";
        return response({ total: 2, matches: all.filter((r) => r.title.toLowerCase().includes(q.toLowerCase())) });
      }
      return response(resolve(path, init));
    });
    open("/profile/reviews");
    await screen.findByRole("heading", { name: "2 reviews" });
    await userEvent.type(screen.getByRole("searchbox"), "icu");
    await userEvent.click(screen.getByRole("button", { name: /Search/ }));
    await screen.findByRole("heading", { name: /1 of 2 reviews match/ });
    expect(screen.getByRole("link", { name: "2024-10-01 · ICU" }).getAttribute("href")).toBe("/events/r1");
    expect(screen.queryByRole("link", { name: "2024-10-02 · 4 West" })).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Show all" }));
    await screen.findByRole("heading", { name: "2 reviews" });
  });

  it("shows fixture disclosures, prioritizes emerging themes, and exposes keyboard navigation", async () => {
    open("/dashboard");
    await screen.findByText(/Sample mode: grades and event types are made-up examples/);
    await screen.findByRole("link", { name: record.event_id });
    // Only themes above their usual level are listed, biggest jump first.
    const rows = document.querySelectorAll(".rising-row");
    expect(rows[0].textContent).toMatch(/emerging theme/i);
    expect(document.body.textContent).not.toMatch(/stable theme/i);
    expect(document.querySelectorAll(".metric.attention")).toHaveLength(1);
    expect(
      screen
        .getByRole("link", { name: "Skip to main content" })
        .getAttribute("href"),
    ).toBe("#main-content");
    expect(
      screen.getByRole("navigation", { name: "Main navigation" }),
    ).toBeTruthy();
    expect(screen.getAllByText("Review first").length).toBeGreaterThan(0);
  });

  it("does not misrepresent an in-flight load as an empty workspace", async () => {
    fetchMock.mockImplementation(() => new Promise(() => {}));
    open("/worklist");
    expect(screen.getByText("Loading reports…")).toBeTruthy();
    expect(screen.queryByText(/No reports yet/)).toBeNull();
  });

  it("keeps the last dashboard snapshot visible when refresh fails and recovers", async () => {
    open("/dashboard");
    await screen.findByRole("link", { name: record.event_id });
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) =>
      path === "/api/dashboard"
        ? response({}, 503)
        : response(resolve(path, init)),
    );
    await userEvent.click(screen.getByRole("button", { name: "Refresh" }));
    await screen.findByText("Showing previously loaded data.");
    expect(screen.getByRole("link", { name: record.event_id })).toBeTruthy();
    expect(screen.getByText(/Last successful update/)).toBeTruthy();
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) =>
      response(resolve(path, init)),
    );
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
  });

  it("does not mistake a failed initial dashboard request for an empty workspace", async () => {
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) =>
      path === "/api/dashboard"
        ? response({}, 500)
        : response(resolve(path, init)),
    );
    open("/dashboard");
    await screen.findByText("Dashboard unavailable.");
    expect(screen.queryByText("Your workspace is ready")).toBeNull();
    expect(screen.queryByText("Review queue is clear")).toBeNull();
    expect(document.querySelector(".metric strong")?.textContent).toBe("—");
  });

  it("offers a real first-report action when the dashboard is empty", async () => {
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) =>
      response(
        path === "/api/dashboard"
          ? {
              ...(resolve(path) as object),
              event_count: 0,
              unreviewed_count: 0,
              priority_unreviewed_count: 0,
              review_queue: [],
              recent_events: [],
              patterns: [],
            }
          : resolve(path, init),
      ),
    );
    open("/dashboard");
    await screen.findByText("Your workspace is ready");
    await userEvent.click(
      screen.getByRole("link", { name: "Add first report" }),
    );
    expect(
      await screen.findByRole("heading", { name: "Add one report" }),
    ).toBeTruthy();
  });

  it("separates a completed review queue from recent reports and stale trends", async () => {
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) =>
      response(
        path === "/api/dashboard"
          ? {
              ...(resolve(path) as object),
              unreviewed_count: 0,
              reviewed_count: 1,
              priority_unreviewed_count: 0,
              review_queue: [],
              recent_events: [{ ...record, ai, review_status: "reviewed" }],
              patterns: [{ ...pattern("old", "emerging"), trend_stale: true }],
            }
          : resolve(path, init),
      ),
    );
    open("/dashboard");
    await screen.findByText("Review queue is clear");
    expect(screen.getByText("Rising fast")).toBeTruthy();
    expect(screen.getByText(/New reports arrived since the weekly counts were last updated/)).toBeTruthy();
    await userEvent.click(
      screen.getByRole("button", { name: "Recent reports" }),
    );
    expect(
      await screen.findByRole("link", { name: record.event_id }),
    ).toBeTruthy();
    expect(screen.queryByText("Review queue is clear")).toBeNull();
  });

  it("opens the matching global worklist filter from a dashboard metric", async () => {
    open("/dashboard");
    await screen.findByRole("link", { name: record.event_id });
    await userEvent.click(
      screen.getByRole("link", { name: /Review first/ }),
    );
    expect(
      (screen.getByLabelText("Show reports") as HTMLSelectElement).value,
    ).toBe("priority");
    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(
          ([path]) => path === "/api/events?offset=0&limit=50&filter=priority",
        ),
      ).toBe(true),
    );
  });

  it("resets pagination when a worklist filter changes", async () => {
    open("/worklist?filter=reviewed&page=2");
    await screen.findByRole("link", { name: record.event_id });
    await userEvent.selectOptions(
      screen.getByLabelText("Show reports"),
      "unreviewed",
    );
    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(
          ([path]) =>
            path === "/api/events?offset=0&limit=50&filter=unreviewed",
        ),
      ).toBe(true),
    );
  });

  it("handles an incompatible dashboard response without crashing", async () => {
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) =>
      response(
        path === "/api/dashboard" ? { event_count: 4 } : resolve(path, init),
      ),
    );
    open("/dashboard");
    await screen.findByText(/Dashboard response is incompatible/);
    expect(screen.getByRole("button", { name: "Try again" })).toBeTruthy();
  });

  it("times out a hung dashboard request and makes retry available", async () => {
    vi.useFakeTimers();
    fetchMock.mockImplementation((path: string, init?: RequestInit) =>
      path === "/api/dashboard"
        ? new Promise((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () =>
              reject(new DOMException("Aborted", "AbortError")),
            );
          })
        : Promise.resolve(response(resolve(path, init))),
    );
    open("/dashboard");
    await act(async () => {
      await vi.advanceTimersByTimeAsync(15000);
    });
    expect(
      screen.getByText("The local API took too long to respond. Try again."),
    ).toBeTruthy();
    expect(
      (screen.getByRole("button", { name: "Try again" }) as HTMLButtonElement)
        .disabled,
    ).toBe(false);
  });

  it("shows a useful API error and recovers through Refresh", async () => {
    let fail = true;
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) =>
      path.startsWith("/api/events?") && fail
        ? response({}, 500)
        : response(resolve(path, init)),
    );
    open("/worklist");
    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.queryByText(/No reports yet/)).toBeNull();
    fail = false;
    await userEvent.click(screen.getByRole("button", { name: "Refresh" }));
    await screen.findByRole("link", { name: record.event_id });
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("uploads an Excel export locally and opens its saved review batch", async () => {
    const batch = {
      id: "test-batch",
      uploaded_at: "2026-11-09T14:00:00Z",
      status: "complete",
      report_count: 1,
      new_count: 1,
      counts: { immediate: 1 },
      fixture_mode: true,
    };
    const file = new File(["authored workbook bytes"], "synthetic.xlsx");
    let uploaded = false;
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) => {
      if (path === "/api/batches" && init?.method === "POST") {
        expect(init.body).toBe(file);
        uploaded = true;
        return response(batch, 202);
      }
      if (path === "/api/batches") return response(uploaded ? [batch] : []);
      if (path.startsWith("/api/batches/test-batch?")) {
        return response({
          batch,
          total: 1,
          items: [{ ...record, ai, batch_tier: "immediate" }],
        });
      }
      return response(resolve(path, init));
    });
    open("/worklist");
    const user = userEvent.setup();
    await user.click(
      screen.getByRole("button", { name: "Upload MIDAS export" }),
    );
    const input = screen.getByLabelText("Excel export") as HTMLInputElement;
    await user.upload(input, file);
    expect(input.files?.[0]).toBe(file);
    fireEvent.submit(input.form!);
    await screen.findByText("Review first: 1");
    expect(
      (screen.getByLabelText("Uploaded file") as HTMLSelectElement).value,
    ).toBe("test-batch");
    await user.click(screen.getByRole("link", { name: record.event_id }));
    await user.click(
      await screen.findByRole("button", { name: "← Back" }),
    );
    await screen.findByText("Review first: 1");
  });

  it("keeps the batch on screen while polling and survives a failed poll", async () => {
    const summary = {
      id: "poll-batch",
      uploaded_at: "2026-11-09T14:00:00Z",
      report_count: 1,
      new_count: 1,
      fixture_mode: true,
    };
    let polls = 0;
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) => {
      if (path === "/api/batches") return response([]);
      if (path.startsWith("/api/batches/poll-batch?")) {
        polls += 1;
        if (polls === 2) return response({ detail: "busy" }, 500);
        const done = polls > 2;
        return response({
          batch: {
            ...summary,
            status: done ? "complete" : "processing",
            counts: done ? { immediate: 1 } : {},
          },
          total: 1,
          items: [
            {
              ...record,
              ai: done ? ai : null,
              batch_tier: done ? "immediate" : null,
            },
          ],
        });
      }
      return response(resolve(path, init));
    });
    open("/worklist?batch=poll-batch");
    await screen.findByText(/Grading reports/);
    expect(screen.getAllByText("Grading…").length).toBeGreaterThan(0);
    // From here on the table must never fall back to the loading placeholder.
    let flashed = false;
    const observer = new MutationObserver(() => {
      if (screen.queryByText("Loading reports…")) flashed = true;
    });
    observer.observe(document.body, { childList: true, subtree: true });
    await screen.findByText("Review first: 1", undefined, { timeout: 6000 });
    observer.disconnect();
    expect(polls).toBe(3);
    expect(flashed).toBe(false);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.queryByText("Pending")).toBeNull();
  }, 10000);

  it("shows a failed batch as not analyzed and explains a refused retry", async () => {
    const batch = {
      id: "failed-batch",
      uploaded_at: "2026-11-09T14:00:00Z",
      status: "failed",
      report_count: 2,
      new_count: 2,
      counts: { immediate: 1 },
      fixture_mode: true,
    };
    let retries = 0;
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) => {
      if (path === "/api/batches") return response([batch]);
      if (path === "/api/batches/failed-batch/retry") {
        retries += 1;
        return response({ detail: "running or complete" }, 409);
      }
      if (path.startsWith("/api/batches/failed-batch?"))
        return response({
          batch,
          total: 2,
          items: [
            { ...record, ai, batch_tier: "immediate" },
            {
              ...record,
              id: "second-event",
              event_id: "SYNTHETIC-UX-02",
              ai: null,
              batch_tier: null,
            },
          ],
        });
      return response(resolve(path, init));
    });
    open("/worklist?batch=failed-batch");
    await screen.findByText(/Grading failed/);
    expect(screen.getAllByText("Not graded").length).toBeGreaterThan(0);
    expect(screen.queryByText("Pending")).toBeNull();
    expect(screen.getByText(/Review first/, { selector: "td *" })).toBeTruthy();
    await userEvent.click(
      screen.getByRole("button", { name: "Try grading again" }),
    );
    expect((await screen.findByRole("alert")).textContent).toMatch(
      /already running or complete/,
    );
    expect(retries).toBe(1);
  });

  it("rejects unusable files before upload and shows the server's row message", async () => {
    const posts: RequestInit[] = [];
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) => {
      if (path === "/api/batches" && init?.method === "POST") {
        posts.push(init);
        return response({ detail: "Row 2: invalid event time." }, 422);
      }
      return response(resolve(path, init));
    });
    open("/worklist");
    const user = userEvent.setup({ applyAccept: false });
    await user.click(
      screen.getByRole("button", { name: "Upload MIDAS export" }),
    );
    const input = screen.getByLabelText("Excel export") as HTMLInputElement;
    for (const bad of [
      new File(["authored bytes"], "synthetic.csv"),
      new File([], "empty.xlsx"),
    ]) {
      await user.upload(input, bad);
      fireEvent.submit(input.form!);
      expect((await screen.findByRole("alert")).textContent).toMatch(
        /non-empty Excel \.xlsx export/,
      );
    }
    expect(posts).toHaveLength(0);
    await user.upload(input, new File(["authored bytes"], "synthetic.xlsx"));
    fireEvent.submit(input.form!);
    await screen.findByText("Row 2: invalid event time.");
    expect(posts).toHaveLength(1);
    expect((posts[0].headers as Record<string, string>)["Content-Type"]).toBe(
      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    );
  });

  it("searches with a POST body, filters and result count, and clears stale results", async () => {
    open("/search");
    const user = userEvent.setup();
    await user.type(screen.getByLabelText("What happened?"), "Synthetic scanner issue");
    await screen.findByRole("option", { name: "Synthetic Unit" });
    await user.selectOptions(screen.getByLabelText("Location"), "Synthetic Unit");
    await user.selectOptions(screen.getByLabelText("Show"), "25");
    await user.click(screen.getByRole("button", { name: "Search" }));
    await screen.findByRole("heading", { name: "1 closest report" });
    expect(screen.getByText("Why it matched:")).toBeTruthy();
    const call = fetchMock.mock.calls.find(([path]) => path === "/api/search")!;
    expect(call[1].method).toBe("POST");
    expect(JSON.parse(call[1].body)).toEqual({
      query: "Synthetic scanner issue",
      top_n: 25,
      location_name: "Synthetic Unit",
      encounter_service: "",
      date_from: null,
      date_to: null,
    });
    await user.type(screen.getByLabelText("What happened?"), " changed");
    expect(screen.queryByRole("region", { name: "Search results" })).toBeNull();
  });

  it("blocks duplicate report saves while in flight and opens the saved report", async () => {
    let finish: (value: Response) => void = () => {};
    fetchMock.mockImplementation((path: string, init?: RequestInit) =>
      path === "/api/events"
        ? new Promise<Response>((r) => {
            finish = r;
          })
        : Promise.resolve(response(resolve(path, init))),
    );
    const user = userEvent.setup();
    open("/worklist");
    await user.click(screen.getByRole("button", { name: "Add one report" }));
    expect((screen.getByLabelText("Report ID *") as HTMLInputElement).value).toMatch(/^MANUAL-/);
    await user.clear(screen.getByLabelText("Report ID *"));
    await user.type(screen.getByLabelText("Report ID *"), record.event_id);
    await user.type(screen.getByLabelText("Event date *"), record.event_date);
    await user.type(
      screen.getByLabelText("Report narrative *"),
      record.event_comments,
    );
    await user.click(
      screen.getByRole("button", { name: "Save and grade" }),
    );
    const pending = screen.getByRole("button", {
      name: "Saving…",
    }) as HTMLButtonElement;
    expect(pending.disabled).toBe(true);
    await user.click(pending);
    expect(
      fetchMock.mock.calls.filter(([path]) => path === "/api/events"),
    ).toHaveLength(1);
    finish(response(record));
    await screen.findByRole("heading", { name: record.event_id });
    expect(
      screen.getByRole("link", { name: "Review queue" }).className,
    ).toContain("active");
  });

  it("keeps human decisions distinct from suggestions and requires explicit selections", async () => {
    open("/events/test-event");
    await screen.findByRole("heading", { name: record.event_id });
    const user = userEvent.setup();
    const grade = () => screen.getByLabelText(/^Grade/) as HTMLSelectElement;
    expect(grade().value).toBe("");
    expect(grade().required).toBe(true);
    expect(screen.getByText(/AI suggested E – Temporary harm, treated/)).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "Use the AI's suggestion" }));
    expect(grade().value).toBe("E");
    await user.selectOptions(grade(), "B2");
    await user.selectOptions(screen.getByLabelText(/^Event type/), "ME");
    await user.click(screen.getByRole("button", { name: "Save decision" }));
    await screen.findByText("Grade B2 – Near miss, caught on purpose");
    expect(screen.getByText("Event type: Medication error")).toBeTruthy();
    await screen.findByText(/Decision saved/);
    // The AI's grade stays marked on the scale after the analyst's decision.
    expect(document.querySelector(".sev-seg.current")?.textContent).toBe("E");
    expect(screen.getByText("Sample mode: not a real prediction")).toBeTruthy();
  });

  it("flags a novel event in the worklist and explains it on the report", async () => {
    const novelAI = {
      ...ai,
      novelty: { novel: true, nearest_similarity: 0.61, threshold: 0.75 },
    };
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) => {
      if (path.startsWith("/api/events?"))
        return response({ total: 1, items: [{ ...record, ai: novelAI }] });
      if (path.endsWith("/ai")) return response(novelAI);
      return response(resolve(path, init));
    });
    open("/worklist");
    await screen.findByText("New kind of event");
    cleanup();
    open("/events/test-event");
    await screen.findByText(/less\s+like the reports before it/);
  });

  it("lists the words that raised and lowered the harm score", async () => {
    const explained = {
      ...ai,
      severity: {
        ...ai.severity,
        harm_words: [{ term: "laceration", effect: 0.0157 }],
        safe_words: [{ term: "bathroom", effect: -0.0022 }],
      },
    };
    fetchMock.mockImplementation(async (path: string, init?: RequestInit) =>
      response(path.endsWith("/ai") ? explained : resolve(path, init)),
    );
    open("/events/test-event");
    await screen.findByText("Why this score");
    expect(screen.getByText("laceration")).toBeTruthy();
    // a word that barely moved the score is left out as noise
    expect(screen.queryByText("bathroom")).toBeNull();
    expect(screen.getByText("laceration").closest("li")?.getAttribute("title")).toMatch(/1\.6 points/);
  });

  it("changes how many similar reports are shown", async () => {
    open("/events/test-event");
    await screen.findByLabelText("Number of similar reports");
    const user = userEvent.setup();
    await user.selectOptions(screen.getByLabelText("Number of similar reports"), "25");
    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(([path]) => path.endsWith("top_n=25")),
      ).toBe(true),
    );
  });

  it("regroups on request and removes the outdated notice on refresh", async () => {
    open("/trends");
    await userEvent.click(await screen.findByRole("button", { name: "Regroup now" }));
    const notice = "Regrouping themes. This takes 5–10 minutes; the app keeps working meanwhile.";
    await screen.findByText(notice);
    await userEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(screen.queryByText(notice)).toBeNull();
  });
});
