import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


# analyst_app/ lives inside the severity repo, so its model is the default.
SEVERITY_REPO = Path(__file__).resolve().parents[2]
# The event-type model lives in the separate 11-buckets repo; use it when it is
# checked out next to this one (MIDAS_EVENT_TYPE_REPO overrides).
_EVENT_TYPE_REPO = SEVERITY_REPO.parent / "11-buckets"
EVENT_TYPE_REPO = str(_EVENT_TYPE_REPO) if _EVENT_TYPE_REPO.is_dir() else ""
EVENT_TYPE_ARTIFACTS = str(_EVENT_TYPE_REPO / "outputs" / "baseline") if EVENT_TYPE_REPO else ""


class Settings(BaseModel):
    database: str = "local_state/midas.sqlite3"
    fixture_mode: bool = False
    embedding_backend: Literal["minilm", "lexical"] = "minilm"
    severity_repo: str = str(SEVERITY_REPO)
    severity_artifacts: str = str(SEVERITY_REPO / "severity_model")
    # Hosting a demo: the public host name (e.g. "me-midas.hf.space") is added to
    # the allowed hosts and origins; a password puts the whole site behind a
    # browser sign-in prompt. Leave both empty for the local, offline app.
    public_host: str = ""
    access_password: str = ""
    # Sign-in with Microsoft (OpenID Connect). Off unless a client ID is set;
    # see backend/auth.py and SIGN_IN.md. The tenant is the organization's
    # Microsoft Entra directory (tenant) ID; oidc_metadata_url instead points
    # at any other OpenID Connect provider.
    oidc_client_id: str = ""
    oidc_client_secret: str = ""
    oidc_tenant: str = ""
    oidc_metadata_url: str = ""
    # Where people open the app, e.g. "http://localhost:8000". Microsoft sends
    # them back to <this>/auth/callback, which must be registered with it.
    auth_base_url: str = ""
    # Signs the session cookie. Empty: a new random key each start, which
    # signs everyone out when the app restarts.
    session_secret: str = ""
    session_hours: int = Field(default=8, ge=1, le=24)
    # Shown on every page when set, e.g. that the data is synthetic.
    demo_notice: str = ""
    # Folder of sample MIDAS exports (.xlsx) the Guide page offers for download,
    # held back from the workspace so a visitor can practise an upload.
    tutorial_dir: str = ""
    # Decode the large tables once at startup (hosted demo) so the first page is fast.
    warm_cache: bool = False
    # The adopted model. "auto" uses DistilBERT when its folder exists (it is
    # trained on a GPU and not in git) and the word-counting model otherwise.
    severity_model: Literal["auto", "distilbert", "tfidf"] = "auto"
    distilbert_artifacts: str = str(SEVERITY_REPO / "distilbert_output" / "grade_len256" / "final")
    event_type_repo: str = EVENT_TYPE_REPO
    event_type_artifacts: str = EVENT_TYPE_ARTIFACTS
    top_n: int = Field(default=5, ge=1, le=10000)
    # Similar reports come from the year before the report (the requirement is "last year").
    similar_lookback_days: int = Field(default=365, ge=1)
    # A report is flagged novel when its closest report from the past year is
    # less similar than this share of reports' closest matches. The cut-off is
    # recomputed on each pattern rebuild, so it adapts to how much history exists.
    novelty_quantile: float = Field(default=0.05, gt=0, lt=1)
    # Below this many earlier reports there is too little history to judge novelty.
    novelty_min_history: int = Field(default=200, ge=1)
    membership_threshold: float = Field(default=0.75, ge=0, le=1)
    cluster_distance: float = Field(default=0.50, gt=0, le=2)
    minimum_cluster_size: int = Field(default=3, ge=2)
    cluster_method: Literal["hdbscan", "agglomerative"] = "agglomerative"
    minimum_event_count: int = Field(default=5, ge=1)  # fewer is never "rising"
    # Regroup themes by itself once this many new reports have arrived since
    # the last regroup (about a day's MIDAS export); 0 turns it off.
    auto_regroup_after: int = Field(default=300, ge=0)
    minimum_percent_increase: float = Field(default=50, ge=0)
    z_score_threshold: float = Field(default=2, ge=0)
    baseline_weeks: int = Field(default=8, ge=2)
    max_pattern_events: int = Field(default=10000, ge=10)

    @classmethod
    def from_env(cls):
        # Pydantic validates strings into the configured numeric/boolean types.
        return cls(
            **{
                key: os.environ["MIDAS_" + key.upper()]
                for key in cls.model_fields
                if "MIDAS_" + key.upper() in os.environ
            }
        )
