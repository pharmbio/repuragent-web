'''Single source of truth for configuration.

Everything tunable lives here and is overridable from the environment, so
behaviour can be changed for a deployment without editing code. Import this
module for `logger` too — it configures logging exactly once.
'''

from __future__ import annotations

import hashlib
import logging
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = REPO_ROOT / ".env"

load_dotenv(ENV_PATH)
load_dotenv()


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# Silences the tokenizers fork warning that HuggingFace emits under uvicorn.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("repuragent")

# --- Identity -----------------------------------------------------------------

APP_TITLE = os.environ.get("APP_TITLE", "Repuragent")
APP_DESCRIPTION = os.environ.get(
    "APP_DESCRIPTION",
    "An AI scientist for drug repurposing: plans a workflow, waits for your "
    "approval, then executes it across literature, knowledge graphs and ADMET models.",
)
GITHUB_URL = os.environ.get("GITHUB_URL", "https://github.com/pharmbio/repuragent")
DOCS_URL = os.environ.get("DOCS_URL", "https://repuragent.readthedocs.io/")

# --- Credentials --------------------------------------------------------------

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
DATABASE_URL = os.environ.get("DATABASE_URL")

if not OPENAI_API_KEY:
    # Previously this defaulted to the placeholder 'sk-***', which turned a
    # missing key into an authentication error from OpenAI several layers deep.
    logger.warning("OPENAI_API_KEY is not set; model calls will fail.")

# --- Filesystem ---------------------------------------------------------------

PERSISTENCE_ROOT = Path(
    os.environ.get("PERSIST_ROOT") or os.environ.get("PERSISTENCE_ROOT") or REPO_ROOT / "persistence"
).resolve()
DATA_ROOT = Path(os.environ.get("DATA_ROOT", PERSISTENCE_ROOT / "data")).resolve()
RESULTS_ROOT = Path(os.environ.get("RESULTS_ROOT", PERSISTENCE_ROOT / "results")).resolve()
MEMORY_ROOT = Path(os.environ.get("MEMORY_ROOT", PERSISTENCE_ROOT / "memory")).resolve()

for _directory in (PERSISTENCE_ROOT, DATA_ROOT, RESULTS_ROOT, MEMORY_ROOT):
    _directory.mkdir(parents=True, exist_ok=True)

# Backwards-compatible alias: several modules and the analysis notebooks refer to
# the memory directory by this name.
MEMORY_DIR = MEMORY_ROOT
DEMO_THREADS_FILE = MEMORY_ROOT / "demo_threads.json"

MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", REPO_ROOT / "models")).resolve()

# --- Models -------------------------------------------------------------------
# One knob per role. The planner and the data agent do the hardest reasoning; the
# routers and judges are single-decision calls and run on a smaller model.

PLANNING_MODEL = os.environ.get("PLANNING_MODEL", "gpt-5.2-2025-12-11")
SUPERVISOR_MODEL = os.environ.get("SUPERVISOR_MODEL", "gpt-5.2-2025-12-11")
DATA_MODEL = os.environ.get("DATA_MODEL", "gpt-5.2-2025-12-11")
RESEARCH_MODEL = os.environ.get("RESEARCH_MODEL", "gpt-5-mini-2025-08-07")
PREDICTION_MODEL = os.environ.get("PREDICTION_MODEL", "gpt-5-mini-2025-08-07")
REPORT_MODEL = os.environ.get("REPORT_MODEL", "gpt-5-mini-2025-08-07")
TASK_CLASSIFIER_MODEL = os.environ.get("TASK_CLASSIFIER_MODEL", "gpt-5-mini-2025-08-07")
APPROVAL_JUDGE_MODEL = os.environ.get("APPROVAL_JUDGE_MODEL", "gpt-5-nano-2025-08-07")
CONTEXT_SUMMARY_MODEL = os.environ.get("CONTEXT_SUMMARY_MODEL", "gpt-5.2-2025-12-11")
EPISODE_EXTRACTION_MODEL = os.environ.get("EPISODE_EXTRACTION_MODEL", "gpt-4o-mini-2024-07-18")

# SOP indexing
SOP_IMAGE_DESCRIPTION_MODEL = os.environ.get("SOP_IMAGE_DESCRIPTION_MODEL", "gpt-5-mini-2025-08-07")
SOP_EMBEDDING_MODEL = os.environ.get("SOP_EMBEDDING_MODEL", "text-embedding-3-large")

# The EMBL AI Librarian (backend/librarian) plans its own sub-queries and judges
# relevance, so it runs its own LLM against an OpenAI-compatible endpoint rather
# than the OpenAI client the agents share. Upstream reads LLM_BASE_URL/LLM_MODEL
# straight from the environment; they are named here instead so this file stays
# the only place a model or an endpoint is chosen, and passed in explicitly.
LIBRARIAN_LLM_BASE_URL = os.environ.get("LIBRARIAN_LLM_BASE_URL") or os.environ.get("LLM_BASE_URL")
LIBRARIAN_MODEL = os.environ.get("LIBRARIAN_MODEL") or os.environ.get("LLM_MODEL")

# Counts every superstep across the graph and its sub-agents, so roughly two per
# model+tool exchange. A plan-driven repurposing run delegates to three
# specialists many times over; 100 truncated those mid-execution.
RECURSION_LIMIT = _int_env("RECURSION_LIMIT", 250)

# --- Server -------------------------------------------------------------------

# `GRADIO_SERVER_*` are read as fallbacks so an existing deployment's environment keeps
# working after the Gradio UI was replaced.
SERVER_HOST = os.environ.get("SERVER_HOST") or os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
SERVER_PORT = _int_env("SERVER_PORT", _int_env("GRADIO_SERVER_PORT", 7860))
# Force the Secure attribute on the session cookie. It is also set automatically when
# the request arrives over https or behind a proxy sending X-Forwarded-Proto: https.
COOKIE_SECURE = _bool_env("COOKIE_SECURE", False)
MAX_UPLOAD_MB = _int_env("MAX_UPLOAD_MB", 200)
CASE_STUDIES_ROOT = Path(os.environ.get("CASE_STUDIES_ROOT", REPO_ROOT / "case_studies")).resolve()
FILE_LIST_REFRESH_INTERVAL_SECONDS = _float_env("FILE_LIST_REFRESH_INTERVAL_SECONDS", 1.0)

POSTGRES_POOL_MIN_SIZE = _int_env("POSTGRES_POOL_MIN_SIZE", 2)
POSTGRES_POOL_MAX_SIZE = _int_env("POSTGRES_POOL_MAX_SIZE", 10)
POSTGRES_POOL_TIMEOUT = _int_env("POSTGRES_POOL_TIMEOUT", 30)

# --- Authentication -----------------------------------------------------------

# Sessions are opaque tokens in Postgres rather than JWTs, so there is no signing
# secret or cookie policy to configure. AUTH_JWT_SECRET is kept only so
# deployments that already set it do not break.
AUTH_JWT_SECRET = os.environ.get("AUTH_JWT_SECRET", "changeme-secret")
AUTH_REFRESH_EXPIRES_DAYS = _int_env("AUTH_REFRESH_EXPIRES_DAYS", 7)
AUTH_PEPPER = os.environ.get("AUTH_PEPPER", "")
PASSWORD_MIN_LENGTH = _int_env("PASSWORD_MIN_LENGTH", 8)

EMAIL_SENDER = os.environ.get("EMAIL_SENDER", "repuragent.uu@gmail.com")
EMAIL_BASE_URL = os.environ.get("EMAIL_BASE_URL", "https://repuragent.serve.scilifelab.se")
SENDGRID_API_KEY = os.environ.get("SENDGRID_API_KEY") or os.environ.get("EMAIL_PROVIDER_API_KEY")
VERIFICATION_TOKEN_TTL_HOURS = _int_env("VERIFICATION_TOKEN_TTL_HOURS", 24)
RESET_TOKEN_TTL_HOURS = _int_env("RESET_TOKEN_TTL_HOURS", 1)

RESULT_RETENTION_DAYS = _int_env("RESULT_RETENTION_DAYS", 2)
RETENTION_INTERVAL_SECONDS = _int_env("RETENTION_INTERVAL_SECONDS", 1800)

DEFAULT_CONVERSATION_TITLE = os.environ.get("DEFAULT_CONVERSATION_TITLE", "New conversation")

# --- Streaming ----------------------------------------------------------------
# Tokens are coalesced before reaching the browser: one UI update per token would
# re-render the whole timeline hundreds of times a second.

STREAM_TOKENS = _bool_env("STREAM_TOKENS", True)
STREAM_FLUSH_SECONDS = _float_env("STREAM_FLUSH_SECONDS", 0.12)
STREAM_FLUSH_CHARS = _int_env("STREAM_FLUSH_CHARS", 180)

# --- Context handling ---------------------------------------------------------

CONTEXT_COMPRESSION = _bool_env("CONTEXT_COMPRESSION", True)
SUMMARY_MAX_MESSAGES = _int_env("SUMMARY_MAX_MESSAGES", 200)
SUMMARY_TRIGGER_MIN_MESSAGES_FIRST = _int_env("SUMMARY_TRIGGER_MIN_MESSAGES_FIRST", 8)
SUMMARY_TRIGGER_MIN_MESSAGES = _int_env("SUMMARY_TRIGGER_MIN_MESSAGES", 20)
SUMMARY_TRIGGER_CHAR_LIMIT = _int_env("SUMMARY_TRIGGER_CHAR_LIMIT", 12000)
SUMMARY_SOURCE_MAX_CHARS = _int_env("SUMMARY_SOURCE_MAX_CHARS", 120000)
SUMMARY_SOURCE_MESSAGE_MAX_CHARS = _int_env("SUMMARY_SOURCE_MESSAGE_MAX_CHARS", 8000)
MEMORY_MAX_ITEMS = _int_env("MEMORY_MAX_ITEMS", 20)
MEMORY_OUTPUTS_MAX_ITEMS = _int_env("MEMORY_OUTPUTS_MAX_ITEMS", 20)

# How many completed exchanges survive compression verbatim. These are what a
# follow-up actually refers to ("now rank them by hERG risk"), and they are
# small, so they are never handed to the summarizer.
CONTEXT_KEEP_TURNS = _int_env("CONTEXT_KEEP_TURNS", 3)
CONTEXT_ANCHOR_REQUEST_MAX_CHARS = _int_env("CONTEXT_ANCHOR_REQUEST_MAX_CHARS", 4000)
CONTEXT_ANCHOR_REPORT_MAX_CHARS = _int_env("CONTEXT_ANCHOR_REPORT_MAX_CHARS", 6000)
CONTEXT_GOAL_MAX_CHARS = _int_env("CONTEXT_GOAL_MAX_CHARS", 2000)
CONTEXT_ARTIFACT_MAX_ITEMS = _int_env("CONTEXT_ARTIFACT_MAX_ITEMS", 25)

# Tool traffic inside the live run: the most recent results stay intact, older
# ones collapse to a stub. Nothing is dropped, so tool_call pairing stays valid.
TOOL_RESULT_MAX_CHARS = _int_env("TOOL_RESULT_MAX_CHARS", 50000)
TOOL_RESULT_RECENT_FULL = _int_env("TOOL_RESULT_RECENT_FULL", 6)
TOOL_RESULT_ELIDED_CHARS = _int_env("TOOL_RESULT_ELIDED_CHARS", 800)

# --- Episodic memory ----------------------------------------------------------

EPISODIC_MAX_EXAMPLES = _int_env("EPISODIC_MAX_EXAMPLES", 2)
EPISODIC_CACHE_TTL_SECONDS = _float_env("EPISODIC_CACHE_TTL_SECONDS", 300.0)

# --- Tools --------------------------------------------------------------------

# Hard cap on a single python_executor result before it reaches the transcript,
# which is replayed to the model on every later call in the run.
PYTHON_OUTPUT_MAX_CHARS = _int_env("PYTHON_OUTPUT_MAX_CHARS", 20000)
# Interpreter sessions kept resident, keyed by (user, conversation).
PYTHON_SESSION_CACHE_SIZE = _int_env("PYTHON_SESSION_CACHE_SIZE", 32)
# Wall-clock ceiling for one python_executor call. LangChain runs sync tools in a
# thread pool, so cancelling a run does not kill the thread: without a ceiling a
# runaway loop holds the conversation's interpreter lock forever. Generous,
# because a genuine knowledge-graph traversal is slow (0 disables).
PYTHON_EXEC_TIMEOUT_SECONDS = _int_env("PYTHON_EXEC_TIMEOUT_SECONDS", 900)
# What agent-written Python may touch (backend/utils/scope_policy.py). A
# conversation reads and writes its own outputs, reads its own uploads, and reads
# the roots below; everything else is refused. `enforce` blocks, `log` only records
# what it would have blocked (for rolling out on a host whose libraries have not been
# checked), `off` disables the runtime check.
PYTHON_SCOPE_ENFORCEMENT = os.environ.get("PYTHON_SCOPE_ENFORCEMENT", "enforce").strip().lower()
# Read-only folders of skills and reference data. A missing folder is skipped.
SKILLS_ROOT = Path(os.environ.get("SKILLS_ROOT", REPO_ROOT / "skills")).resolve()
PYTHON_EXTRA_READ_ROOTS = [
    Path(item).resolve()
    for item in [str(DATA_ROOT / "api_related_data"), *os.environ.get("PYTHON_EXTRA_READ_ROOTS", "").split(os.pathsep)]
    if item.strip()
]
# Outbound connections from agent-written Python: `public-only` refuses loopback,
# private, link-local and metadata addresses (the app's own port, the database,
# cloud credentials); `open` allows everything; `none` refuses every connection.
PYTHON_NETWORK_POLICY = os.environ.get("PYTHON_NETWORK_POLICY", "public-only").strip().lower()
# Private ranges to allow anyway, e.g. an egress proxy: comma-separated CIDRs.
PYTHON_NETWORK_ALLOWED_CIDRS = [
    item.strip() for item in os.environ.get("PYTHON_NETWORK_ALLOWED_CIDRS", "").split(",") if item.strip()
]
# Save matplotlib figures a run leaves unsaved into the conversation output
# scope. The server is headless, so plt.show() is a no-op and an unsaved figure —
# often the actual deliverable — is lost silently.
FIGURE_AUTOSAVE = _bool_env("FIGURE_AUTOSAVE", True)

# Above this size read_files returns a preview envelope (metadata, head, tail and
# how to get the rest) instead of the whole file.
READ_FILES_PREVIEW_THRESHOLD_CHARS = _int_env("READ_FILES_PREVIEW_THRESHOLD_CHARS", 60000)
READ_FILES_PREVIEW_HEAD_LINES = _int_env("READ_FILES_PREVIEW_HEAD_LINES", 40)
READ_FILES_PREVIEW_TAIL_LINES = _int_env("READ_FILES_PREVIEW_TAIL_LINES", 10)

# Literature. `literature_search_litsense` is one ranked-passage request and
# returns in seconds; `literature_search_librarian` is a whole retrieval pipeline
# — a planning call, seven Europe PMC searches, a full-text fetch per returned
# paper and a batched relevance pass — and takes minutes.
#
# There is no result cap here on purpose. How many papers come back is the
# relevance judge's decision, taken after reading the evidence, and a number set
# in this file would be a guess made before it. The pipeline's own knobs —
# sub-query count, page size, judge batch size — live in
# `backend/librarian/librarian/config.toml`, shipped with the values upstream
# measured its reported accuracy with.
#
# Fetching and BM25-ranking each paper's full text is what that accuracy comes
# from; turning it off falls back to abstract-only paragraphs and is much faster.
LIBRARIAN_FULL_TEXT = _bool_env("LIBRARIAN_FULL_TEXT", True)

# CPSign (Java) ADMET models.
CPSIGN_JAR = Path(os.environ.get("CPSIGN_JAR", MODELS_ROOT / "CPSign" / "cpsign-2.0.0-fatjar.jar"))
CPSIGN_CONFIDENCE = _float_env("CPSIGN_CONFIDENCE", 0.80)
CPSIGN_TIMEOUT_SECONDS = _int_env("CPSIGN_TIMEOUT_SECONDS", 900)

__all__ = [name for name in dir() if name.isupper() or name in {"logger", "REPO_ROOT"}]
