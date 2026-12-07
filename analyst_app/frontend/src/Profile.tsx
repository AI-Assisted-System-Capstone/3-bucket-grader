import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ArrowRight, LogOut, Search } from "lucide-react";
import { Empty, ErrorNote, Heading, Loading, useLoad } from "./main";
import { eventTypeName, gradeText } from "./labels";

export type Review = {
  event_id: string;
  title: string;
  grade: string;
  event_type_code: string;
  created_at: string;
};

export type Me = {
  auth_enabled: boolean;
  user: { name: string; email: string; signed_in_at: number } | null;
  review_count: number;
  reviews: Review[];
  activity: { action: string; created_at: string; event_id: string | null }[];
};

const when = (iso: string) => new Date(iso).toLocaleString();

function ReviewTable({ reviews, label }: { reviews: Review[]; label: string }) {
  return (
    <div className="table-wrap" role="region" aria-label={label} tabIndex={0}>
      <table>
        <thead>
          <tr>
            <th>Report</th>
            <th>Your grade</th>
            <th>Event type</th>
            <th>Saved</th>
          </tr>
        </thead>
        <tbody>
          {reviews.map((r) => (
            <tr key={r.event_id + r.created_at}>
              <td>
                <Link to={"/events/" + r.event_id}>{r.title}</Link>
              </td>
              <td>{gradeText(r.grade)}</td>
              <td>{eventTypeName(r.event_type_code)}</td>
              <td>{when(r.created_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ProfilePage() {
  const me = useLoad<Me>("/me");
  if (me.loading) return <Loading text="Loading your profile…" />;
  if (!me.data) return <ErrorNote text={me.error} />;
  const { user, auth_enabled, reviews, review_count, activity } = me.data;
  return (
    <>
      <Heading
        eyebrow="PROFILE"
        title={user ? user.name : "Local analyst"}
        description={
          user
            ? "Signed in with your Microsoft account."
            : "Sign-in is off on this computer, so everything you do is recorded as the local analyst."
        }
        action={
          user && (
            <a className="button secondary" href="/auth/logout">
              <LogOut size={16} /> Sign out
            </a>
          )
        }
      />
      <section className="panel" aria-label="Account">
        <dl className="profile-facts">
          <dt>Name</dt>
          <dd>{user ? user.name : "Local analyst"}</dd>
          <dt>Email</dt>
          <dd>{user ? user.email : "—"}</dd>
          <dt>Signed in</dt>
          <dd>{user ? when(new Date(user.signed_in_at * 1000).toISOString()) : "—"}</dd>
          <dt>Sign-in</dt>
          <dd>{auth_enabled ? "Microsoft" : "Off (local, single-user)"}</dd>
          <dt>Reports reviewed</dt>
          <dd>{review_count}</dd>
        </dl>
      </section>
      <section className="panel" aria-label="Your reviews">
        <div className="section-title">
          <h2>Your reviews</h2>
          <Link to="/profile/reviews">
            {review_count > reviews.length ? `See all ${review_count}` : "See all"} <ArrowRight size={16} />
          </Link>
        </div>
        {reviews.length ? (
          <>
            <ReviewTable reviews={reviews} label="Your most recent reviews" />
            <p className="muted">Your {reviews.length} most recent, newest first.</p>
          </>
        ) : (
          <Empty text="You have not recorded a decision yet. Open a report from the review queue to start." />
        )}
      </section>
      <section className="panel" aria-label="Your recent activity">
        <div className="section-title">
          <h2>Your recent activity</h2>
          <span className="muted">From the audit log</span>
        </div>
        <p className="muted">
          The app records who signs in, opens a report, saves a decision, uploads an export or renames
          a theme, with the time. This is your part of that record.
        </p>
        {activity.length ? (
          <ul className="activity-list">
            {activity.map((a, i) => (
              <li key={i}>
                <span>
                  {a.event_id ? <Link to={"/events/" + a.event_id}>{a.action}</Link> : a.action}
                </span>
                <span className="muted">{when(a.created_at)}</span>
              </li>
            ))}
          </ul>
        ) : (
          <Empty text="No activity recorded yet." />
        )}
      </section>
    </>
  );
}

type AllReviews = { total: number; matches: Review[] };

export function ReviewsPage() {
  const [params, setParams] = useSearchParams();
  const q = params.get("q") || "";
  const [text, setText] = useState(q);
  const list = useLoad<AllReviews>("/me/reviews?q=" + encodeURIComponent(q));
  return (
    <>
      <Heading
        eyebrow="PROFILE"
        title="All your reviews"
        description="Every decision you have saved, newest first."
        action={
          <Link className="button secondary" to="/profile">
            Back to profile
          </Link>
        }
      />
      <section className="panel" aria-label="Find a review">
        <form
          className="review-search"
          role="search"
          onSubmit={(e) => {
            e.preventDefault();
            setParams(text.trim() ? { q: text.trim() } : {});
          }}
        >
          <label>
            Find a review by its title
            <input
              type="search"
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="e.g. 4 West or 2024-10-03"
            />
          </label>
          <button className="button" type="submit">
            <Search size={16} /> Search
          </button>
          {q && (
            <button
              className="button secondary"
              type="button"
              onClick={() => {
                setText("");
                setParams({});
              }}
            >
              Show all
            </button>
          )}
        </form>
        <p className="muted">Shows reviews whose title contains exactly what you type (capitals don't matter).</p>
      </section>
      {list.loading && <Loading text="Loading your reviews…" />}
      <ErrorNote text={list.error} />
      {list.data && (
        <section className="panel" aria-label="Your reviews">
          <div className="section-title" role="status">
            <h2>
              {q
                ? `${list.data.matches.length} of ${list.data.total} ${list.data.total === 1 ? "review" : "reviews"} match “${q}”`
                : `${list.data.total} ${list.data.total === 1 ? "review" : "reviews"}`}
            </h2>
          </div>
          {list.data.matches.length ? (
            <ReviewTable reviews={list.data.matches} label="All your reviews" />
          ) : (
            <Empty text={q ? "No review titles contain that text." : "You have not recorded a decision yet."} />
          )}
        </section>
      )}
    </>
  );
}
