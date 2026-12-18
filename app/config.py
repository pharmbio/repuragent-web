'''Single source of truth for configuration.

Everything tunable lives here and is overridable from the environment, so
behaviour can be changed for a deployment without editing code. Import this
module for `logger` too — it configures logging exactly once.
'''

from __future__ import annotations

import hashlib
import json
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


def _json_env(name: str, default: dict) -> dict:
    """A JSON object from the environment, falling back to `default` when unusable."""

    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = json.loads(raw)
    except ValueError:
        logging.getLogger("repuragent").warning("%s is not valid JSON; using the default.", name)
        return default
    if not isinstance(parsed, dict):
        logging.getLogger("repuragent").warning("%s must be a JSON object; using the default.", name)
        return default
    return parsed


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

DATABASE_URL = os.environ.get("DATABASE_URL")

# --- LLM service --------------------------------------------------------------
# Every model — chat and embedding — is served by SciLifeLab's Open LLM service:
# an OpenAI-*compatible* Chat Completions endpoint in front of open-weight models.
# There is no OpenAI account behind this app any more, and no `OPENAI_API_KEY`.
#
# "OpenAI-compatible" is the wire protocol, not the vendor: `langchain-openai` is
# still the client, and `openai` is still a dependency, because that is the SDK the
# endpoint speaks. Two things that protocol does *not* carry here:
#
# * No `/responses` route — a request there is answered `405 Method Not Allowed`,
#   so this app is on Chat Completions and `AIMessage.content` is a plain string.
#   Conversations checkpointed before the move still hold Responses-shaped content
#   (`reasoning` / `function_call` blocks), and every reader in `core/agents/context.py`
#   still handles both: old threads keep working.
# * No server-side reasoning to replay, which is what `store=False` plus encrypted
#   reasoning used to buy. Thinking is turned off instead, in `OPENLLM_EXTRA_BODY`.

# The key is the one thing that cannot be written down here, so it is the only thing
# `.env` carries. The base URL, the model ids and the temperature are constants below
# rather than `os.environ.get` with a default, because a default that `.env` also sets
# is two sources of truth and the file silently wins. `OPENLLM_EXTRA_BODY` stays
# environment-readable: it is the escape hatch for a model that rejects the default.
OPENLLM_API_KEY = os.environ.get("OPENLLM_API_KEY")

OPENLLM_BASE_URL = "https://openllm.scilifelab.se/api"
# Every chat role falls back to this one. Ids served at the time of writing, each
# checked against the endpoint:
#   Qwen/Qwen3.8-27B   262k context, tool calls, structured output, multimodal.
#   Qwen3-235B-A22B    tool calls and structured output, slower, *not* multimodal
#                      despite what the service's own metadata claims — so it cannot
#                      be SOP_IMAGE_DESCRIPTION_MODEL.
#   Mistral-Large-3-675B-Instruct-2512-NVFP4
#                      tool calls, but only with OPENLLM_EXTRA_BODY={} (see below).
#   gemma3-27b         multimodal, but emits no tool calls at all: it answers chat
#                      and so looks healthy, while no agent here can use it.
#   bge-m3             embeddings, 1024 dimensions. Not a chat model.
OPENLLM_MODEL = "Qwen/Qwen3.8-27B"
# The OpenAI reasoning models rejected a temperature; these take one, and **not 0**.
# At 0 a repeated tool call is an absorbing state: a deterministic tool returns what it
# returned last time, the additions to the prompt carry no new information, the argmax
# does not move, and the agent re-sends the identical call until `RECURSION_LIMIT` ends
# the run — observed at 107 consecutive identical `python_executor` calls, each exactly
# 171 output tokens.
#
# Raising it is not the cure, and measuring said so. Four completions of one prompt,
# counting distinct outputs: at 0 with thinking off, 1 of 4; at 0.7 with thinking off,
# still only 3 of 4, and a real run looped anyway for 22 identical calls. With thinking
# left on it was 4 of 4 at *every* temperature, 0 included. The deliberation step is what
# varies the output; temperature only widens an already-peaked distribution. So this is
# a contributing setting, and `RefuseRepeatedToolCalls` is what actually bounds the
# failure — see `OPENLLM_EXTRA_BODY` below and `TOOL_REPEAT_LIMIT`.
OPENLLM_TEMPERATURE = 1.0
# Passed straight through to the serving stack on every call. The default turns
# Qwen3's thinking mode off: left on, the `<think>` block arrives as ordinary
# content and lands in the transcript and in the report. It is a vLLM chat-template
# argument and not universal — Mistral-Large refuses it outright (*"chat_template is
# not supported for Mistral tokenizers"*), so that model needs `OPENLLM_EXTRA_BODY={}`.
OPENLLM_EXTRA_BODY = _json_env(
    "OPENLLM_EXTRA_BODY", {"chat_template_kwargs": {"enable_thinking": False}}
)

if not OPENLLM_API_KEY:
    # Previously the OpenAI key defaulted to the placeholder 'sk-***', which turned a
    # missing key into an authentication error from the provider several layers deep.
    logger.warning("OPENLLM_API_KEY is not set; model calls will fail.")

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
# One knob per role, each falling back to OPENLLM_MODEL. The split that used to be
# here — the planner and the data agent on the strongest model, the routers and
# judges on a cheaper one — is gone with the OpenAI tiers: the service prices
# nothing per token, so there is no reason to route a role to a weaker model. Set a
# role's variable to override it, which is how one role goes on another served id.
# Every one of them is built by `backend/utils/chat_models.py`.


def _role_model(name: str) -> str:
    """The model id for one role: its own variable, else OPENLLM_MODEL.

    Parameters:
    ---------
    name (str): the environment variable for this role, e.g. `PLANNING_MODEL`.

    Returns:
    ----------
    model_id (str): the model id this role is built with.
    """

    override = os.environ.get(name)
    return override.strip() if override and override.strip() else OPENLLM_MODEL


PLANNING_MODEL = _role_model("PLANNING_MODEL")
SUPERVISOR_MODEL = _role_model("SUPERVISOR_MODEL")
DATA_MODEL = _role_model("DATA_MODEL")
RESEARCH_MODEL = _role_model("RESEARCH_MODEL")
PREDICTION_MODEL = _role_model("PREDICTION_MODEL")
REPORT_MODEL = _role_model("REPORT_MODEL")
TASK_CLASSIFIER_MODEL = _role_model("TASK_CLASSIFIER_MODEL")
APPROVAL_JUDGE_MODEL = _role_model("APPROVAL_JUDGE_MODEL")
CONTEXT_SUMMARY_MODEL = _role_model("CONTEXT_SUMMARY_MODEL")
EPISODE_EXTRACTION_MODEL = _role_model("EPISODE_EXTRACTION_MODEL")

# SOP indexing. The description model reads page images, so it has to be a served
# model that is genuinely multimodal — which `Qwen3-235B-A22B` is not, whatever the
# service's metadata says. The embedding model is `bge-m3`, and the index committed
# in `persistence/` is built with it: `COLLECTION_NAME` carries the model id and the
# indexer refuses a manifest naming a different one, so changing this means
# `python -m backend.sop_rag.sop_indexer --rebuild` rather than a silent mismatch.
SOP_IMAGE_DESCRIPTION_MODEL = _role_model("SOP_IMAGE_DESCRIPTION_MODEL")
SOP_EMBEDDING_MODEL = "bge-m3"

# How many identical consecutive tool calls an agent may make before the next one is
# refused instead of run (`RefuseRepeatedToolCalls`). 1 and 2 are a call and a retry,
# which is legitimate after a transient failure; by 3 the agent has stopped choosing.
# Observed before this existed: 22 byte-identical `python_executor` calls in one run and
# 107 in another, each ending at RECURSION_LIMIT with nothing recorded. 0 disables it.
TOOL_REPEAT_LIMIT = _int_env("TOOL_REPEAT_LIMIT", 3)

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

# CPSign (Java) ADMET models.
CPSIGN_JAR = Path(os.environ.get("CPSIGN_JAR", MODELS_ROOT / "CPSign" / "cpsign-2.0.0-fatjar.jar"))
CPSIGN_CONFIDENCE = _float_env("CPSIGN_CONFIDENCE", 0.80)
CPSIGN_TIMEOUT_SECONDS = _int_env("CPSIGN_TIMEOUT_SECONDS", 900)

__all__ = [name for name in dir() if name.isupper() or name in {"logger", "REPO_ROOT"}]
