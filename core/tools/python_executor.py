'''The data agent's work engine: Python in a restricted interpreter.

Code runs through `backend/utils/local_python_executor.py` (an AST-walking
interpreter adapted from smolagents), not `exec`, and only modules in
`DEFAULT_AUTHORIZED_IMPORTS` can be imported.

Three properties matter more than the sandbox itself:

* **State is per conversation.** Interpreters are keyed by `(user_id,
  conversation_id)` with a per-session lock, so concurrent users never share a
  namespace and `reset_python_state` clears only the caller's session. It used to
  be one namespace for the whole process.
* **Files are scoped, and the agent does not get to decide what scoped means.** A
  conversation reads and writes its own outputs, reads its own uploads and a short
  list of read-only folders, and nothing else. `backend/utils/scope_policy.py` makes
  that decision from the resolved path. It is applied twice: before the code runs
  (`scope_static`, which refuses a literal path outside the scope and reports every
  problem at once) and while it runs (`scope_enforcer`, an audit hook that sees every
  file, process and network operation whichever library makes it, so
  `pd.read_csv`, `Path.read_text` and `plt.savefig` are judged exactly like `open`).
* **Figures are not lost.** The server is headless, so `plt.show()` does nothing;
  a figure the run leaves unsaved is written into the output scope and its path
  reported back.

Output is capped, because a tool result is replayed to the model on every later
call in the run.
'''

from __future__ import annotations

import builtins
import os
import threading
from pathlib import Path
from typing import Any, Dict

from langchain_core.tools import tool

from app.config import (
    FIGURE_AUTOSAVE,
    PYTHON_EXEC_TIMEOUT_SECONDS,
    PYTHON_OUTPUT_MAX_CHARS,
    PYTHON_SCOPE_ENFORCEMENT,
    PYTHON_SESSION_CACHE_SIZE,
    logger,
)
from backend.utils import figure_capture, scope_native, scope_static
from backend.utils.cancellation import ExecutionCancelled as ToolCancelled
from backend.utils.cancellation import cancel_event
from backend.utils.local_python_executor import (
    BASE_BUILTIN_MODULES,
    ExecutionCancelled,
    ExecutionTimeout,
    InterpreterError,
    local_python_executor,
    reset_executor_state,
    set_attribute_wrapper,
    set_max_executor_sessions,
)
from backend.utils.output_paths import (
    ANONYMOUS_USER,
    DEFAULT_CONVERSATION,
    get_current_conversation_id,
    get_current_user_id,
)
from backend.utils.scope_enforcer import mode_is_off, run_enforced
from backend.utils.scope_policy import ScopeViolation, build_policy, make_enforcement

set_max_executor_sessions(PYTHON_SESSION_CACHE_SIZE)
set_attribute_wrapper(scope_native.wrap_attribute)
if FIGURE_AUTOSAVE:
    figure_capture.install()


# Deliberately absent: the repository's own packages (`app`, `backend`, `core`,
# which expose the interpreter internals and the credentials loaded in
# `app.config`), host access (`os`, `sys`, `dotenv`), live-frame introspection
# (`inspect`) and `pickle`, whose `loads` runs arbitrary code from an uploaded
# file. Paths are handled with `pathlib`. `tests/test_sandbox.py` pins this list.
DEFAULT_AUTHORIZED_IMPORTS = [
    "pandas",
    "numpy",
    "scipy",
    "sklearn",
    "matplotlib",
    "seaborn",
    "plotly",
    "rdkit",
    "pybel",
    "networkx",
    "openpyxl",
    "chembl_webresource_client",
    "pubchempy",
    "Bio",
    "asyncio",
    "fuzzywuzzy",
    "httpx",
    "json",
    "ntpath",
    "pathlib",
    "posixpath",
    "requests",
    "sqlalchemy",
    "textwrap",
]
AUTHORIZED_IMPORTS = sorted(set(BASE_BUILTIN_MODULES) | set(DEFAULT_AUTHORIZED_IMPORTS))


def _scope_ids():
    '''Read the conversation this call belongs to, refusing to guess.

    The scope used to fall back to a shared `anonymous-user` / `default-thread` when it was missing,
    so a lost context quietly became a bucket every such call shared.

    Returns:
    ----------
    ids (tuple): `(user_id, conversation_id)`, or None when either is missing.
    '''

    user_id = get_current_user_id()
    conversation_id = get_current_conversation_id()
    if not user_id or not conversation_id:
        return None
    return user_id, conversation_id


def _session_key(user_id, conversation_id):
    '''Interpreter identity: one namespace per user per conversation.

    Parameters:
    ---------
    user_id (str): the conversation's owner.
    conversation_id (str): the conversation.

    Returns:
    ----------
    key (str): `<user>::<conversation>`, so no two conversations share an interpreter.
    '''

    key = f"{user_id}::{conversation_id}"
    return key


def _bound_output(result):
    '''Keep one tool result from dominating the transcript.

    The middle of an oversized dump is dropped rather than the tail, because the
    tail usually holds the answer.

    Parameters:
    ---------
    result (any): whatever the interpreter returned.

    Returns:
    ----------
    bounded (any): containers untouched; oversized text with its middle replaced by a note saying how much was dropped.
    '''

    if isinstance(result, (dict, list, tuple, set)):
        return result
    text = result if isinstance(result, str) else (str(result) if result is not None else None)
    if text is None or len(text) <= PYTHON_OUTPUT_MAX_CHARS:
        return result
    head = int(PYTHON_OUTPUT_MAX_CHARS * 0.6)
    tail = PYTHON_OUTPUT_MAX_CHARS - head
    omitted = len(text) - head - tail
    return (
        f"{text[:head]}\n\n"
        f"... [{omitted:,} characters omitted from the middle of this output. "
        "Narrow the selection, aggregate, or write the full result to a file under "
        "the output scope and read it back in pieces.] ...\n\n"
        f"{text[-tail:]}"
    )


_warm_lock = threading.Lock()
_warmed = False

# Heavy libraries load native code and read their own data the first time they are imported. Doing
# that here, outside the scope check, means the check never has to allow a library to go looking for
# itself, and the first call of a conversation is not the slow one.
_WARM_UP_MODULES = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "matplotlib.pyplot",
    "seaborn",
    "networkx",
    "openpyxl",
    "requests",
    "httpx",
    "rdkit.Chem",
    "Bio",
    "plotly.graph_objects",
)


def _warm_up():
    '''Import the authorised libraries once per process, before any call is checked.'''

    global _warmed
    if _warmed:
        return
    with _warm_lock:
        if _warmed:
            return
        for name in _WARM_UP_MODULES:
            try:
                __import__(name)
            except Exception as exc:  # noqa: BLE001 - an optional library may be absent
                logger.info("python_executor warm-up skipped %s: %s", name, type(exc).__name__)
        scope_native.install_pandas_guards()
        try:
            import threadpoolctl

            threadpoolctl.threadpool_info()
            from sklearn.utils.fixes import _get_threadpool_controller

            _get_threadpool_controller()
        except Exception:  # noqa: BLE001 - best effort
            pass
        _warmed = True


def _mode_requires_write(mode: str) -> bool:
    return any(flag in mode for flag in ("w", "a", "x", "+"))


def _build_execution_context(policy) -> Dict[str, Any]:
    '''Values injected into the interpreter namespace on every call.

    Parameters:
    ---------
    policy (ScopePolicy): this conversation's policy, which every helper below defers to.

    Returns:
    ----------
    context (dict): `output_root`, `upload_root`, `prepare_output_path`, `input_path`, `ensure_output_dir` and the sandboxed `open`, bound to this conversation's scope.
    '''

    output_root = Path(policy.output_root)
    upload_root = Path(policy.upload_root)

    def ensure_output_dir(subfolder: str = "") -> str:
        return policy.output_dir(subfolder)

    def prepare_output_path(filename: str, subfolder: str = "") -> str:
        return policy.output_file(filename, subfolder)

    def input_path(name: str) -> str:
        return policy.input_file(name)

    def scoped_open(
        file,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
        closefd: bool = True,
        opener=None,
    ):
        '''`open`, restricted to this conversation's files.

        Reads resolve a bare name against the conversation's uploads, then its
        outputs, so `open("candidates.csv")` finds the upload the user just made
        without an absolute path. Writes may only land in the output scope.

        Parameters:
        ---------
        file (str or Path): path to open, resolved against this conversation's uploads, then its outputs.
        mode (str): as builtin `open`; any write mode is confined to the output scope.
        buffering (int): as builtin `open`.
        encoding (str): as builtin `open`.
        errors (str): as builtin `open`.
        newline (str): as builtin `open`.
        closefd (boolean): as builtin `open`.
        opener (callable): as builtin `open`.

        Returns:
        ----------
        handle (file object): the opened file, or a `ScopeViolation` when the path is outside the scope.
        '''

        if not isinstance(mode, str) or not mode:
            raise ValueError("open() mode must be a non-empty string.")
        if opener is not None:
            raise ValueError("Custom file openers are not supported in python_executor.")

        text = os.fspath(file)
        candidate = Path(text)
        writing = _mode_requires_write(mode)

        if candidate.is_absolute():
            target = candidate
        elif writing:
            target = output_root / candidate
        else:
            found = policy.find_input(text)
            target = Path(found) if found else output_root / candidate

        resolved = policy.require(target, "write" if writing else "read", event="open")
        if writing:
            Path(resolved).parent.mkdir(parents=True, exist_ok=True)

        return builtins.open(
            resolved,
            mode=mode,
            buffering=buffering,
            encoding=encoding,
            errors=errors,
            newline=newline,
            closefd=closefd,
        )

    return {
        "user_id": policy.user_id,
        "conversation_id": policy.conversation_id,
        "output_root": str(output_root),
        "output_root_path": output_root,
        "upload_root": str(upload_root),
        "output_scope": policy.describe(),
        "ensure_output_dir": ensure_output_dir,
        "prepare_output_path": prepare_output_path,
        "input_path": input_path,
        "open": scoped_open,
        "Path": Path,
    }


def _refusal(code, policy, problems, ran, recovery):
    '''Build the tool result for a call the scope check refused.

    Parameters:
    ---------
    code (str): what the agent submitted.
    policy (ScopePolicy): the conversation's policy.
    problems (list): one line per refusal.
    ran (boolean): True when the code started before the refusal.
    recovery (str): what to do next.

    Returns:
    ----------
    result (dict): `ok: false` with the error type, each problem, what is allowed and a recovery hint.
    '''

    heading = "Stopped part-way: " if ran else "Not run: "
    result = {
        "ok": False,
        "error_type": "ScopeViolation",
        "error": heading + " ".join(problems),
        "problems": problems,
        "allowed": policy.describe(),
        "input_code": code,
        "recovery": recovery,
    }
    return result


@tool
def python_executor(code: str):
    '''Run Python for data work: inspection, analysis, scoring, plotting, file output.

    Variables, imports and functions persist across calls within this conversation,
    so build up state in small, inspectable steps rather than one large script.

    You may read your uploads and your outputs, and write only to your outputs.
    Anything else is refused, and the refusal says what to use instead. Every call is
    given, already scoped to this conversation: `output_root`, `upload_root`,
    `output_root_path`, `output_scope`, `user_id`, `conversation_id`,
    `prepare_output_path(filename, subfolder="")`, `input_path(name)`,
    `ensure_output_dir(subfolder="")`, and an `open` for your files.

    Build every path with the helpers: `input_path("candidates.csv")` finds a file you
    uploaded or produced and returns its full path; `prepare_output_path("ranked.csv")`
    returns the full path to write to. Pass that string to `pd.read_csv`, `df.to_csv`,
    `plt.savefig` and so on. A bare name like `"ranked.csv"` handed straight to pandas
    is refused, because it would resolve against the server rather than your files.
    Pickle, subprocesses, environment changes and connections to private addresses are
    not available.

    Matplotlib figures you do not save yourself are saved into the output scope and
    their paths reported back — this server is headless, so `plt.show()` displays
    nothing.

    Parameters:
    ---------
    code (str): The Python to execute.

    Returns:
    ----------
    result (any): The value of the last statement, or its printed output. On failure, a dict
    with `ok: false`, the error type, the message and a recovery hint.
    '''

    ids = _scope_ids()
    if ids is None:
        return {
            "ok": False,
            "error_type": "NoScope",
            "error": "python_executor was called without a user and conversation, so there is no scope to run it in.",
            "input_code": code,
        }
    user_id, conversation_id = ids
    session_key = _session_key(user_id, conversation_id)
    policy = build_policy(user_id, conversation_id)
    enforcement = make_enforcement(policy)

    # Before running
    if PYTHON_SCOPE_ENFORCEMENT != "off":
        findings = scope_static.check_code(code, policy)
        if findings and PYTHON_SCOPE_ENFORCEMENT == "enforce":
            logger.warning("scope refused before running (user=%s conversation=%s)", user_id, conversation_id)
            problems = [
                f"line {item.line}: {item.problem}." + (f" {item.fix}" if item.fix else "")
                for item in findings
            ]
            return _refusal(
                code,
                policy,
                problems,
                ran=False,
                recovery=(
                    "Nothing was executed. Rewrite the code so every file path comes from "
                    "input_path(...) or prepare_output_path(...), then run it again."
                ),
            )
        if findings:
            logger.warning("scope would refuse: %s", scope_static.format_findings(findings))

    _warm_up()
    context = _build_execution_context(policy)
    before_figures = figure_capture.snapshot_open_figures() if FIGURE_AUTOSAVE else ()
    guard = None if mode_is_off(PYTHON_SCOPE_ENFORCEMENT) else (lambda work: run_enforced(enforcement, work))

    try:
        result = local_python_executor(
            code,
            AUTHORIZED_IMPORTS,
            variables=context,
            session_key=session_key,
            timeout=PYTHON_EXEC_TIMEOUT_SECONDS or None,
            cancel_event=cancel_event(),
            run_guard=guard,
        )
    except ExecutionCancelled:
        figure_capture.forget_session(session_key)
        # Propagate: the run is being torn down, so there is nobody to hand a
        # recovery hint to.
        raise ToolCancelled("Python execution stopped at your request.")
    except ExecutionTimeout as exc:
        figure_capture.forget_session(session_key)
        return {
            "ok": False,
            "error_type": "ExecutionTimeout",
            "error": str(exc),
            "input_code": code,
            "recovery": (
                "The Python session was reset, so variables from before the timeout "
                "are gone. Split the work into smaller calls, narrow the query, pass "
                "explicit timeouts to network calls, and write intermediate results "
                "to files under the output scope so progress survives."
            ),
        }
    except InterpreterError as exc:
        if enforcement.violations or "ScopeViolation" in str(exc):
            problems = [str(item) for item in enforcement.violations] or [str(exc)]
            return _refusal(
                code,
                policy,
                problems,
                ran=True,
                recovery=(
                    "The blocked operation did not happen, and the call stopped there; "
                    "variables assigned before it may exist. Rewrite it using "
                    "input_path(...) and prepare_output_path(...) for every file."
                ),
            )
        return {
            "ok": False,
            "error_type": "InterpreterError",
            "error": str(exc),
            "input_code": code,
            "authorized_imports": AUTHORIZED_IMPORTS,
        }

    if FIGURE_AUTOSAVE:
        saved = figure_capture.capture_unsaved_figures(
            session_key=session_key,
            before=before_figures,
            prepare_output_path=context["prepare_output_path"],
        )
        if saved:
            listing = "\n".join(f"- {path}" for path in saved)
            note = (
                "\n\n[figures] These figures were still unsaved, so they were written "
                f"to the output scope for you:\n{listing}\n"
                "Reference these paths, or call savefig yourself to control the "
                "filename and format."
            )
            result = (result if isinstance(result, str) else str(result or "")) + note

    if enforcement.violations:
        listing = "\n".join(f"- {item}" for item in enforcement.violations)
        result = (result if isinstance(result, str) else str(result or "")) + (
            "\n\n[scope] The call finished, but these operations were blocked and did not "
            f"happen:\n{listing}"
        )

    return _bound_output(result)


@tool
def reset_python_state():
    '''Clear this conversation's Python session: all variables and definitions.

    Use it when accumulated state has become misleading — a stale DataFrame, a
    shadowed name, a repeated failure that survives your fixes. Only this
    conversation's interpreter is affected.

    Returns:
    ----------
    message (str): confirmation that this conversation's variables and definitions are gone.
    '''

    ids = _scope_ids()
    if ids is None:
        return "No conversation is active, so there is no Python session to reset."
    session_key = _session_key(*ids)
    reset_executor_state(session_key)
    figure_capture.forget_session(session_key)
    return "Python session reset. All previously defined variables and functions are gone."


__all__ = ["AUTHORIZED_IMPORTS", "python_executor", "reset_python_state"]
