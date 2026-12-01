import contextlib
import hashlib
import re
from collections import Counter
from datetime import date, timedelta
from typing import Protocol

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, HashingVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from .contracts import EventInput, normalized_text, now


class VectorStore(Protocol):
    def replace(self, records: list, vectors: np.ndarray) -> None: ...
    def search(self, vector: np.ndarray, top_n: int, before=None, exclude=None, after=None, where=None) -> list: ...


class CosineStore:
    """Exact O(Nd) search, no NxN matrix. Replace with pgvector behind this interface."""

    def __init__(self):
        self.records, self.vectors = [], np.empty((0, 384), dtype=np.float32)

    def replace(self, records, vectors):
        self.records = records
        self.vectors = (
            normalize(np.asarray(vectors, dtype=np.float32)) if len(vectors) else np.empty((0, 384))
        )

    def extend(self, records, vectors):
        """Add reports without re-normalising the ones already held."""
        if not len(records):
            return
        added = normalize(np.asarray(vectors, dtype=np.float32))
        self.records = self.records + list(records)
        self.vectors = added if not len(self.vectors) else np.vstack([self.vectors, added])

    def search(self, vector, top_n, before=None, exclude=None, after=None, where=None):
        if top_n < 1:
            raise ValueError("top_n must be positive")
        if not self.records:
            return []
        vector = normalize(np.asarray(vector).reshape(1, -1))[0]
        scores = self.vectors @ vector
        eligible = [
            i
            for i, r in enumerate(self.records)
            if r["id"] != exclude
            and (before is None or r["event_date"] < before)
            and (after is None or r["event_date"] >= after)
            and (where is None or where(r))
        ]
        # Stable secondary key makes ties reproducible. Strictly earlier dates avoid
        # claiming same-day events are historical when only a date is available.
        eligible.sort(key=lambda i: (-float(scores[i]), self.records[i]["id"]))
        return [
            dict(
                event_id=self.records[i]["id"],
                source_event_id=self.records[i].get("event_id"),
                similarity=float(np.clip(scores[i], -1, 1)),
                location_name=self.records[i]["location_name"],
                event_date=self.records[i]["event_date"],
            )
            for i in eligible[:top_n]
        ]


class LocalEncoder:
    def __init__(self, backend="minilm"):
        self.backend, self.model = backend, None
        if backend == "minilm":
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device="cpu",
                local_files_only=True,
            )
            self.version = "all-MiniLM-L6-v2-384-intake-v1"
        elif backend == "lexical":
            # Explicit offline lexical fallback. Stable vocabulary-free hashing means
            # persisted vectors remain comparable across inserts and process restarts.
            self.model = HashingVectorizer(
                n_features=384,
                alternate_sign=False,
                stop_words="english",
                ngram_range=(1, 2),
                norm="l2",
            )
            self.version = "LEXICAL-hashing-384-intake-v1"
        else:
            raise ValueError("MIDAS_EMBEDDING_BACKEND must be minilm or lexical")

    def encode(self, texts):
        if self.backend == "minilm":
            values = self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        else:
            values = self.model.transform(texts).toarray()
        if values.shape != (len(texts), 384) or not np.isfinite(values).all():
            raise ValueError("Invalid embedding dimensions or values")
        return normalize(values).astype(np.float32)


class ThemeNamer(Protocol):
    def name(self, texts: list) -> dict: ...


# Words that appear in nearly every report and say nothing about the theme.
REPORT_STOP_WORDS = sorted(
    ENGLISH_STOP_WORDS
    | {"patient", "patients", "pt", "pts", "noted", "harm", "occurred", "event", "staff",
       "room", "unit", "reported", "report", "pm", "am", "routine", "required", "care",
       "identified", "observed", "notified", "subsequently", "immediately", "time",
       "shift", "team", "nurse", "nursing", "rn", "dr", "md", "service", "department",
       "additional", "following", "prior", "upon", "approximately", "documented",
       "confirmed", "provided", "remained", "stable", "adverse", "impact", "noted",
       "effects", "monitoring", "treatment", "clinical", "process", "located", "area"}
)
_TOKEN = re.compile(r"[a-z][a-z0-9-]+")


def _surface(term, texts):
    """The term as reports usually write it, so "ct" shows as "CT"."""
    forms = Counter(
        m.group(0)
        for t in texts[:200]
        for m in re.finditer(r"\b" + re.escape(term) + r"\b", t, re.I)
    )
    best = forms.most_common(1)[0][0] if forms else term
    return best if best.isupper() and len(best) <= 5 else best.lower()


def _readable(keywords):
    """Lead with the best two-word phrase ("medication list", "weight entered"),
    which says more than single words, then add one distinct word:
    ['list', 'discharge', 'medication list'] -> 'Medication list, discharge'."""
    phrases = [k for k in keywords if " " in k]
    picked = [phrases[0]] if phrases else []
    for word in keywords:
        if len(picked) == 2:
            break
        if any(w.lower() in p.lower().split() or p.lower() in w.lower() for p in picked for w in word.split()):
            continue
        picked.append(word)
    text = ", ".join(picked) or "Recurring reports"
    return text[:1].upper() + text[1:]


class KeywordNamer:
    """Names a theme by the words that set its reports apart from all reports.

    fit() sees every report once (and the location/service names to leave out,
    since "sicu" or "pcu" says where, not what); name() then scores a theme's
    words by how much more often they appear in it than overall.
    """

    def __init__(self):
        self.vectorizer = None

    def fit(self, texts, exclude=()):
        excluded = set(REPORT_STOP_WORDS)
        for value in exclude:
            excluded |= set(_TOKEN.findall(str(value or "").lower()))
        self.vectorizer = TfidfVectorizer(
            stop_words=sorted(excluded), ngram_range=(1, 2), max_features=5000, min_df=2,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]+\b",
        )
        try:
            self.background = np.asarray(self.vectorizer.fit_transform(texts).mean(axis=0)).ravel()
            self.terms = self.vectorizer.get_feature_names_out()
        except ValueError:
            self.vectorizer = None

    def name(self, texts):
        if self.vectorizer is None:
            self.fit(texts)
        if self.vectorizer is None:
            return dict(name="Recurring reports", keywords=["Recurring reports"])
        inside = np.asarray(self.vectorizer.transform(texts).mean(axis=0)).ravel()
        # Distinctive and frequent: high inside the theme, low everywhere else.
        scores = inside * np.log1p(inside / (self.background + 1e-4))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.terms[i]))
        keywords = [str(self.terms[i]) for i in order[:6] if scores[i] > 0]
        if not keywords:
            keywords = ["Recurring reports"]
        # A two-word phrase must appear in 15%+ of the theme, not just a pair that
        # only meets across a sentence break in a few reports.
        lowered = [t.lower() for t in texts]
        usable = [
            k for k in keywords
            if " " not in k
            or sum(bool(re.search(r"\b" + re.escape(k) + r"\b", t)) for t in lowered) >= 0.15 * len(texts)
        ] or keywords
        return dict(name=_readable([_surface(k, texts) for k in usable]), keywords=keywords)


def theme_signature(keywords):
    return "|".join(sorted(keywords[:3]))


def memberships_for(vector, themes, threshold):
    # Multi-label: independent threshold for every theme, not argmax.
    return [
        dict(theme_id=t["theme_id"], label=t["name"], membership_score=float(score))
        for t in themes
        for score in [np.clip(np.dot(vector, t["centroid"]), -1, 1)]
        if score >= threshold
    ]


def weekly_trend(theme_id, dates, settings, as_of=None):
    # rebuild() passes the newest report date so imported historical exports
    # still show a trend; today's date is only the fallback.
    as_of = as_of or date.today()
    # Compare complete weeks to complete weeks; never a partial current week.
    week = as_of - timedelta(days=as_of.weekday() + 7)
    counts = Counter(d - timedelta(days=d.weekday()) for d in dates if d <= as_of)
    start = week - timedelta(weeks=settings.baseline_weeks)
    timeline = [
        dict(
            week=(start + timedelta(weeks=i)).isoformat(),
            count=counts[start + timedelta(weeks=i)],
        )
        for i in range(settings.baseline_weeks + 1)
    ]
    baseline_values = [point["count"] for point in timeline[:-1]]
    baseline, current = float(np.mean(baseline_values)), timeline[-1]["count"]
    # Poisson variance floor keeps zero/constant baselines finite and explainable.
    scale = max(float(np.std(baseline_values)), float(np.sqrt(baseline)), 1.0)
    z = (current - baseline) / scale
    percent = (current - baseline) / baseline * 100 if baseline > 0 else None
    support = current >= settings.minimum_event_count
    increase = current > 0 if baseline == 0 else percent >= settings.minimum_percent_increase
    status = (
        "emerging"
        if support and increase and z >= settings.z_score_threshold
        else ("watch" if support and increase else "stable")
    )
    return dict(
        theme_id=theme_id,
        current_count=current,
        baseline_count=baseline,
        percent_change=percent,
        new_from_zero=baseline == 0 and current > 0,
        trend_score=z,
        status=status,
        period_start=week.isoformat(),
        period_end=(week + timedelta(days=6)).isoformat(),
        as_of=as_of.isoformat(),
        timeline=timeline,
        created_at=now(),
        explanation="Last complete week versus prior zero-filled weeks; association, not causation.",
    )


class PatternService:
    def __init__(self, settings, database, encoder=None, store=None, namer=None):
        self.settings, self.db = settings, database
        self.encoder = encoder or LocalEncoder(settings.embedding_backend)
        self.version = self.encoder.version
        self.store = store or CosineStore()
        self.namer = namer or KeywordNamer()
        self.refresh()

    def refresh(self):
        """Bring the in-memory search store up to date with stored embeddings.

        The first call loads everything; later calls read only embeddings
        written since, so grading a report no longer re-reads every report
        (which made large uploads slow down as the workspace grew).
        """
        if getattr(self, "_seen_rowid", None) is None or not hasattr(self.store, "extend"):
            records = {r["id"]: r for r in self.db.all("events")}
            rows = self.db.since("event_embeddings", 0)
            stored = [
                e for _, e in rows if e["model_version"] == self.version and e["event_id"] in records
            ]
            self.store.replace(
                [records[e["event_id"]] for e in stored], [e["vector"] for e in stored]
            )
            self._held = {e["event_id"] for e in stored}
            self._seen_rowid = rows[-1][0] if rows else 0
            return
        rows = self.db.since("event_embeddings", self._seen_rowid)
        if not rows:
            return
        self._seen_rowid = rows[-1][0]
        fresh = [
            e for _, e in rows if e["model_version"] == self.version and e["event_id"] not in self._held
        ]
        records = [self.db.get("events", e["event_id"]) for e in fresh]
        pairs = [(r, e) for r, e in zip(records, fresh) if r]
        self.store.extend([r for r, _ in pairs], [e["vector"] for _, e in pairs])
        self._held.update(r["id"] for r, _ in pairs)

    def embed(self, record):
        old = self.db.get("event_embeddings", record["id"])
        if old and old["model_version"] == self.version:
            return np.asarray(old["vector"], dtype=np.float32)
        event = EventInput(**{key: record[key] for key in EventInput.model_fields if key in record})
        vector = self.encoder.encode([normalized_text(event)])[0]
        self.db.put(
            "event_embeddings",
            record["id"],
            dict(
                event_id=record["id"],
                vector=vector.tolist(),
                model_version=self.version,
                created_at=now(),
            ),
        )
        return vector

    def lookback_start(self, event_date):
        start = date.fromisoformat(str(event_date)) - timedelta(days=self.settings.similar_lookback_days)
        return start.isoformat()

    def novelty_cutoff(self, records, vectors):
        """Similarity below which a report counts as novel.

        For every report with enough history, find its closest report from the
        year before it; the cut-off is the novelty_quantile of those values.
        """
        if not len(records):
            return None
        vectors = normalize(np.asarray(vectors, dtype=np.float32))
        days = np.array([date.fromisoformat(r["event_date"]).toordinal() for r in records])
        lookback = self.settings.similar_lookback_days
        nearest = []
        for start in range(0, len(records), 1000):
            rows = slice(start, start + 1000)
            sims = vectors[rows] @ vectors.T
            earlier = (days[None, :] < days[rows, None]) & (
                days[None, :] >= days[rows, None] - lookback
            )
            enough = earlier.sum(axis=1) >= self.settings.novelty_min_history
            sims = np.where(earlier, sims, -np.inf).max(axis=1)
            nearest.extend(sims[enough].tolist())
        if not nearest:
            return None
        return float(np.quantile(nearest, self.settings.novelty_quantile))

    def novelty(self, vector, record):
        """Is anything in the past year close to this report?

        None until a pattern rebuild has set the cut-off, or when the report
        has too little history to judge.
        """
        state = self.db.get("pattern_state", "novelty") or {}
        threshold = state.get("threshold")
        if threshold is None:
            return None
        history = self.store.search(
            vector,
            self.settings.novelty_min_history,
            before=record["event_date"],
            exclude=record["id"],
            after=self.lookback_start(record["event_date"]),
        )
        if len(history) < self.settings.novelty_min_history:
            return None
        nearest = history[0]["similarity"]
        return dict(novel=nearest < threshold, nearest_similarity=nearest, threshold=threshold)

    def analyze(self, record, top_n=None):
        vector = self.embed(record)
        self.refresh()
        similar = self.store.search(
            vector,
            top_n or self.settings.top_n,
            before=record["event_date"],
            exclude=record["id"],
            after=self.lookback_start(record["event_date"]),
        )
        novelty = self.novelty(vector, record)
        themes = memberships_for(vector, self.db.all("themes"), self.settings.membership_threshold)
        self.db.set_memberships(record["id"], themes)
        self.db.put(
            "similar_events",
            record["id"],
            dict(
                event_id=record["id"],
                matches=similar,
                novelty=novelty,
                model_version=self.version,
                created_at=now(),
            ),
        )
        return similar, themes, novelty

    def search(self, query, top_n, where=None):
        # Queries use the same narrative-only form of the normalized intake representation.
        return self.store.search(self.encoder.encode([query])[0], top_n, where=where)

    def rebuild(self, as_of=None, lock=None):
        """Regroup every report into themes.

        `lock` (the services lock) is held only to read the reports at the
        start and to save the result at the end; the slow clustering in
        between runs without it, so grading and search keep working.
        """
        guard = lock or contextlib.nullcontext()
        with guard:
            records = self.db.all("events")
            if len(records) > self.settings.max_pattern_events:
                raise ValueError(
                    "Pattern rebuild exceeds local MVP capacity; use a larger vector service"
                )
            vectors = np.array([self.embed(r) for r in records])
            self.refresh()
            self.db.put(
                "pattern_state",
                "novelty",
                dict(threshold=self.novelty_cutoff(records, vectors), created_at=now()),
            )
            if len(records) < self.settings.minimum_cluster_size:
                self.db.replace_patterns([], [], [])
                return []
        method = self.settings.cluster_method
        if method == "hdbscan":
            try:
                import hdbscan

                labels = hdbscan.HDBSCAN(
                    min_cluster_size=self.settings.minimum_cluster_size,
                    min_samples=1,
                    metric="euclidean",
                ).fit_predict(vectors)
            except ImportError:
                method = "agglomerative"
        if method == "agglomerative":
            labels = AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=self.settings.cluster_distance,
            ).fit_predict(vectors)
        elif method != "hdbscan":
            raise ValueError("Unsupported cluster method")
        if hasattr(self.namer, "fit"):
            self.namer.fit(
                [r["event_comments"] for r in records],
                {r.get(f) for r in records for f in ("location_name", "encounter_service", "facility")},
            )
        names = (self.db.get("pattern_state", "theme_names") or {}).get("names", {})
        themes, theme_labels = [], []
        for label in sorted(set(labels) - {-1}):
            indices = np.flatnonzero(labels == label)
            if len(indices) < self.settings.minimum_cluster_size:
                continue
            centroid = normalize(vectors[indices].mean(axis=0).reshape(1, -1))[0]
            members = [records[i] for i in indices]
            representative = sorted(indices, key=lambda i: -float(vectors[i] @ centroid))[:3]
            # Content-derived identity is deterministic for identical rebuilds.
            identity = "|".join(sorted(r["id"] for r in members))
            theme_id = "theme-" + hashlib.sha256(identity.encode()).hexdigest()[:12]
            named = self.namer.name([r["event_comments"] for r in members])
            # A name an analyst chose sticks to the theme with the same top keywords.
            custom = names.get(theme_signature(named["keywords"]))
            themes.append(
                dict(
                    theme_id=theme_id,
                    **named,
                    **({"name": custom, "renamed": True} if custom else {}),
                    centroid=centroid.tolist(),
                    representative_event_ids=[records[i]["id"] for i in representative],
                    cluster_method=method,
                    model_version=self.version,
                    created_at=now(),
                )
            )
            theme_labels.append(label)
        # The reports that formed a theme always belong to it; other reports
        # join any theme they are close enough to (multi-label).
        cluster_of = {}
        for theme, label in zip(themes, theme_labels):
            for i in np.flatnonzero(labels == label):
                cluster_of[records[i]["id"]] = theme
        memberships = []
        for r, vector in zip(records, vectors):
            found = memberships_for(vector, themes, self.settings.membership_threshold)
            own = cluster_of.get(r["id"])
            if own and own["theme_id"] not in {m["theme_id"] for m in found}:
                score = float(np.clip(np.dot(vector, own["centroid"]), -1, 1))
                found.append(
                    dict(theme_id=own["theme_id"], label=own["name"], membership_score=score)
                )
            memberships += [dict(event_id=r["id"], **m) for m in found]
        ai = {result["event_id"]: result for result in self.db.all("ai_results")}
        as_of = as_of or max(date.fromisoformat(r["event_date"]) for r in records)
        trends = []
        for theme in themes:
            member_ids = {m["event_id"] for m in memberships if m["theme_id"] == theme["theme_id"]}
            members = [r for r in records if r["id"] in member_ids]
            dates = [date.fromisoformat(r["event_date"]) for r in members]
            theme.update(
                event_count=len(members),
                first_seen=min(dates).isoformat() if dates else None,
                last_seen=max(dates).isoformat() if dates else None,
                event_type_distribution=dict(
                    Counter(
                        (ai.get(r["id"], {}).get("event_type") or {}).get(
                            "event_type_code", "unavailable"
                        )
                        for r in members
                    )
                ),
                severity_distribution=dict(
                    Counter(
                        (ai.get(r["id"], {}).get("severity") or {}).get("grade", "unavailable")
                        for r in members
                    )
                ),
                location_distribution=dict(
                    Counter(r["location_name"] or "Unspecified" for r in members)
                ),
                facility_distribution=dict(
                    Counter(r["facility"] or "Unspecified" for r in members)
                ),
            )
            trends.append(weekly_trend(theme["theme_id"], dates, self.settings, as_of))
        with guard:
            self.db.replace_patterns(themes, memberships, trends)
            # Reports graded while the clustering ran join the new themes too.
            seen = {r["id"] for r in records}
            for record in self.db.all("events"):
                if record["id"] in seen:
                    continue
                stored = self.db.get("event_embeddings", record["id"])
                if stored:
                    found = memberships_for(
                        np.asarray(stored["vector"]), themes, self.settings.membership_threshold
                    )
                    self.db.set_memberships(record["id"], found)
            self.db.put(
                "pattern_state", "regrouped", dict(report_count=len(records), created_at=now())
            )
        self.backfill_novelty(records, vectors)
        return themes

    def backfill_novelty(self, records, vectors):
        """Judge every stored report against the new cut-off.

        Reports analyzed before the first rebuild (or before there was enough
        history) were stored without a novelty result; without this they would
        never be flagged even when nothing like them exists.
        """
        for record, vector in zip(records, vectors):
            result = self.db.get("ai_results", record["id"])
            if result is None:
                continue
            novelty = self.novelty(vector, record)
            if result.get("novelty") != novelty:
                result["novelty"] = novelty
                self.db.put("ai_results", record["id"], result)
