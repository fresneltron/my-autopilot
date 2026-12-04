import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors, types

from github_client import GitHubClient
from tools import (
    CODER_DECLARATIONS,
    EVALUATOR_DECLARATIONS,
    delete_file,
    execute_pytest,
    list_files,
    read_file,
    run_python_script,
    run_tests_tool,
    write_file,
    replace_in_file,
)

PRIMARY_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
CANDIDATE_MODELS = list(
    dict.fromkeys(
        [
            PRIMARY_MODEL,
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-flash-latest",
        ]
    )
)

DEV_BRANCH = "autopilot-dev"
MAX_FIX_ATTEMPTS = 3

HACKATHON_CONTEXT = (
    "Hackathon context: Predictive Maintenance on industrial sensor data.\n"
    "Targets: risk_7d (0..1, scored by Average Precision) and fault_type (scored by Macro-F1 on faulty rows).\n"
    "Strict rules:\n"
    "- NO future data leakage: features for day t may ONLY use data <= day t. Never normalize across the full dataset including test.\n"
    "- NO overfitting to asset_id (~20% of test assets are unseen): do not pass raw asset_id to the model.\n"
    "- Use rolling trends (7d, 14d), deviations relative to load and ambient temperature, and 'days since last repair'.\n"
    "- Inference & demo explanations (RU + KK) must run 100% locally with NO external API calls.\n"
    "- predictions.csv must pass validate.py and beat baseline in evaluate.py.\n"
    "- Never commit files larger than 25 MB.\n"
    "- EFFICIENCY RULE: Call multiple `read_file` calls in parallel in a SINGLE turn to save API quota."
    "- NEVER create temporary patch/debug scripts like fix_*.py or debug_*.py; edit files directly with `replace_in_file` or `write_file`."
)


def run_git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        check=check,
    )


def _load_tz_text() -> str:
    tz_path = Path("TZ.md")
    if tz_path.is_file():
        return tz_path.read_text(encoding="utf-8", errors="replace")[:12000]
    res = run_git("show", "origin/main:TZ.md", check=False)
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout[:12000]
    return ""


def _extract_text(resp: types.GenerateContentResponse) -> str:
    if not resp.candidates or not resp.candidates[0].content:
        return ""
    parts = resp.candidates[0].content.parts or []
    texts = [
        p.text
        for p in parts
        if getattr(p, "text", None) and not getattr(p, "thought", False)
    ]
    return "\n".join(texts)


class ModelRotator:
    def __init__(self, clients: list[genai.Client]) -> None:
        self.clients = clients
        self.pairs: list[tuple[int, str]] = [
            (idx, model)
            for model in CANDIDATE_MODELS
            for idx in range(len(clients))
        ]
        self.active_pair: tuple[int, str] = self.pairs[0]
        self.exhausted_pairs: set[tuple[int, str]] = set()

    @property
    def active_label(self) -> str:
        idx, model = self.active_pair
        return f"{model} (key #{idx + 1})" if len(self.clients) > 1 else model

    def generate(
        self,
        contents: list[types.Content],
        system_instruction: str,
        declarations: list[dict[str, Any]],
    ) -> types.GenerateContentResponse:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[types.Tool(function_declarations=declarations)],
        )
        available = [p for p in self.pairs if p not in self.exhausted_pairs]
        if not available:
            available = self.pairs
        ordered = (
            [self.active_pair] + [p for p in available if p != self.active_pair]
            if self.active_pair in available
            else available
        )
        last_exc: Exception | None = None

        for key_idx, model_name in ordered:
            client = self.clients[key_idx]
            delay = 5
            for attempt in range(2):
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                    self.active_pair = (key_idx, model_name)
                    return resp
                except errors.APIError as exc:
                    last_exc = exc
                    msg = str(exc)
                    if exc.code == 404:
                        print(f"[LLM] {model_name} unavailable (404), switching...")
                        self.exhausted_pairs.add((key_idx, model_name))
                        break
                    if exc.code == 429 and ("PerDay" in msg or "limit: 20" in msg):
                        print(f"[LLM] {model_name} (key #{key_idx + 1}) daily quota exhausted, switching...")
                        self.exhausted_pairs.add((key_idx, model_name))
                        break
                    if exc.code in (429, 500, 503):
                        if attempt == 0:
                            print(f"[LLM] {model_name} busy ({exc.code}), retrying in {delay}s...")
                            time.sleep(delay)
                            delay *= 2
                        else:
                            print(f"[LLM] {model_name} still busy ({exc.code}), switching...")
                    else:
                        raise

        assert last_exc is not None
        raise last_exc


def _dispatch_tool(name: str, args: dict[str, Any]) -> str:
    try:
        if name == "list_files":
            return list_files(args.get("directory", "."))
        if name == "read_file":
            path = args.get("path") or args.get("file_path") or args.get("file")
            if not path:
                return "Error: missing required argument 'path'."
            return read_file(
                path,
                int(args.get("start_line", 1)),
                int(args.get("end_line", 800)),
            )
        if name == "write_file":
            path = args.get("path") or args.get("file_path")
            if not path or "content" not in args:
                return "Error: missing required arguments 'path' and 'content'."
            return write_file(path, args["content"])
        if name == "replace_in_file":
            path = args.get("path") or args.get("file_path")
            if not path or "old_text" not in args or "new_text" not in args:
                return "Error: missing required arguments 'path', 'old_text', 'new_text'."
            return replace_in_file(path, args["old_text"], args["new_text"])
        if name == "delete_file":
            path = args.get("path") or args.get("file_path")
            if not path:
                return "Error: missing required argument 'path'."
            return delete_file(path)
        if name == "run_python":
            script = args.get("script") or args.get("path") or args.get("file")
            if not script:
                return "Error: missing required argument 'script' (e.g. 'train.py')."
            return run_python_script(script, args.get("args", ""))
        if name == "run_tests":
            return run_tests_tool(args.get("args", ""))
        return f"Error: unknown tool '{name}'"
    except Exception as exc:
        return f"Error executing tool '{name}': {exc}"


def prepare_dev_branch() -> str:
    run_git("fetch", "origin")
    remote_check = run_git(
        "show-ref", "--verify", "--quiet", f"refs/remotes/origin/{DEV_BRANCH}", check=False
    )
    if remote_check.returncode == 0:
        run_git("checkout", "-f", "-B", DEV_BRANCH, f"origin/{DEV_BRANCH}")
    else:
        run_git("checkout", "-f", "-B", DEV_BRANCH)
    base_commit = run_git("rev-parse", "HEAD").stdout.strip()
    print(f"[Git] On branch {DEV_BRANCH} at {base_commit[:8]}")
    return base_commit


def rollback(base_commit: str) -> None:
    print(f"[Git] Rolling back to {base_commit[:8]}...")
    run_git("reset", "--hard", base_commit)
    run_git("clean", "-fd")


def run_evaluator(rotator: ModelRotator, gh: GitHubClient) -> None:
    print("[Evaluator] No open issues found. Analyzing repository & metrics...")
    prepare_dev_branch()
    repo_files = list_files(".")
    tz_text = _load_tz_text()
    tz_block = f"\n\nFull Technical Specification (TZ.md):\n```\n{tz_text}\n```\n" if tz_text else ""

    system_instruction = (
        "You are an autonomous Kaggle Grandmaster & Principal ML Engineer (Evaluator/Critic).\n"
        f"{HACKATHON_CONTEXT}\n\n"
        "Inspect key files in parallel (read_file) and optionally run evaluate.py via run_python "
        "to check current validation metrics. Audit the project against TZ.md and propose ONE "
        "concrete, high-impact improvement via `propose_issue`."
    )
    prompt_text = (
        f"Repository files:\n```\n{repo_files}\n```\n"
        f"{tz_block}\n"
        "Audit the current solution on branch autopilot-dev against ALL requirements, "
        "hints, metrics (Average Precision & Macro-F1), and demo criteria in TZ.md. "
        "Propose ONE highest-impact improvement as a GitHub Issue."
    )
    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt_text)],
        )
    ]

    for _ in range(10):
        resp = rotator.generate(contents, system_instruction, EVALUATOR_DECLARATIONS)
        if not resp.candidates or not resp.candidates[0].content:
            break

        contents.append(resp.candidates[0].content)
        if not resp.function_calls:
            break

        tool_parts: list[types.Part] = []
        for fc in resp.function_calls:
            args = dict(fc.args) if fc.args else {}
            if fc.name == "propose_issue":
                title = str(args["title"]).strip()
                body = (
                    str(args["body"]).strip()
                    + "\n\n---\n*Автоматически создано Агентом-Критиком (Evaluator).*"
                )
                created = gh.create_issue(title, body, labels=["autopilot-generated"])
                print(f"[Evaluator] Created issue #{created['number']}: {title}")
                run_coder(rotator, gh, created)
                return

            print(f"[Tool] {fc.name}")
            result = _dispatch_tool(fc.name, args)
            tool_parts.append(
                types.Part.from_function_response(
                    name=fc.name,
                    response={"result": result},
                    id=getattr(fc, "id", None),
                )
            )

        contents.append(types.Content(role="user", parts=tool_parts))

    print("[Evaluator] Finished without proposing an issue.")


def _run_coder_turns(
    rotator: ModelRotator,
    contents: list[types.Content],
    system_instruction: str,
    max_turns: int,
) -> str:
    last_text = ""
    for _ in range(max_turns):
        resp = rotator.generate(contents, system_instruction, CODER_DECLARATIONS)
        if not resp.candidates or not resp.candidates[0].content:
            break

        contents.append(resp.candidates[0].content)
        extracted = _extract_text(resp)
        if extracted:
            last_text = extracted

        if not resp.function_calls:
            break

        tool_parts: list[types.Part] = []
        for fc in resp.function_calls:
            print(f"[Tool] {fc.name}")
            args = dict(fc.args) if fc.args else {}
            result = _dispatch_tool(fc.name, args)
            tool_parts.append(
                types.Part.from_function_response(
                    name=fc.name,
                    response={"result": result},
                    id=getattr(fc, "id", None),
                )
            )

        contents.append(types.Content(role="user", parts=tool_parts))
    return last_text


def run_coder(rotator: ModelRotator, gh: GitHubClient, issue: dict[str, Any]) -> None:
    issue_num = issue["number"]
    issue_title = issue["title"]
    issue_body = issue.get("body") or "(no description)"
    print(f"[Coder] Working on issue #{issue_num}: {issue_title}")

    base_commit = prepare_dev_branch()
    repo_files = list_files(".")
    tz_text = _load_tz_text()
    tz_block = f"\n\nReference TZ.md:\n```\n{tz_text}\n```\n" if tz_text else ""

    system_instruction = (
        "You are an autonomous Senior ML Engineer & Python Developer (Coder).\n"
        f"{HACKATHON_CONTEXT}\n\n"
        "Workflow:\n"
        "1. Read needed files in parallel in 1-2 turns using `read_file` (use end_line=800).\n"
        "2. Implement clean, modular code using `write_file`.\n"
        "3. Run training/validation scripts via `run_python` and write unit tests.\n"
        "4. Always verify with `run_tests` (pytest) before finishing."
    )

    user_prompt = (
        f"GitHub Issue #{issue_num}: {issue_title}\n\n"
        f"Description:\n{issue_body}\n\n"
        f"Current repository files:\n```\n{repo_files}\n```\n"
        f"{tz_block}\n"
        "Implement this step completely and verify with scripts and pytest."
    )
    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_prompt)],
        )
    ]

    summary = _run_coder_turns(rotator, contents, system_instruction, max_turns=20)

    exit_code, test_output = execute_pytest("-q")
    passed = exit_code in (0, 5)

    if not passed:
        for attempt in range(1, MAX_FIX_ATTEMPTS + 1):
            print(f"[Coder] Tests failed (code {exit_code}). Fix attempt {attempt}/{MAX_FIX_ATTEMPTS}...")
            fix_prompt = (
                f"Tests failed (attempt {attempt}/{MAX_FIX_ATTEMPTS}) with exit code {exit_code}.\n"
                f"Pytest output:\n```\n{test_output}\n```\n"
                "Analyze the failure, fix the code/tests using `write_file`, and verify."
            )
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=fix_prompt)],
                )
            )
            summary = _run_coder_turns(rotator, contents, system_instruction, max_turns=10)
            exit_code, test_output = execute_pytest("-q")
            if exit_code in (0, 5):
                passed = True
                break

    if not passed:
        rollback(base_commit)
        gh.add_labels(issue_num, ["autopilot-failed"])
        gh.comment_issue(
            issue_num,
            (
                f"### ❌ Автопилот не смог решить задачу после {MAX_FIX_ATTEMPTS} попыток исправления\n\n"
                f"Все локальные изменения откачены (`git reset --hard`).\n\n"
                f"**Последний вывод `pytest` (код {exit_code}):**\n"
                f"```text\n{test_output}\n```"
            ),
        )
        print(f"[Coder] Failed to fix tests for issue #{issue_num}. Rolled back.")
        sys.exit(1)

    status = run_git("status", "--porcelain").stdout.strip()
    if not status:
        gh.comment_issue(
            issue_num,
            f"### ℹ️ Изменения не внесены\n\n{summary}",
        )
        print(f"[Coder] No changes produced for issue #{issue_num}.")
        return

    run_git("add", "-A")
    commit_msg = f"feat(autopilot): resolve #{issue_num} - {issue_title[:60]}"
    run_git("commit", "-m", commit_msg)
    commit_sha = run_git("rev-parse", "--short", "HEAD").stdout.strip()
    run_git("push", "-u", "origin", DEV_BRANCH)

    changed_files = run_git("diff", "--name-only", base_commit, "HEAD").stdout.strip()
    gh.comment_issue(
        issue_num,
        (
            f"### ✅ Задача выполнена автономным агентом\n\n"
            f"- **Ветка:** `{DEV_BRANCH}`\n"
            f"- **Коммит:** `{commit_sha}`\n"
            f"- **Модель:** `{rotator.active_label}`\n\n"
            f"**Изменённые файлы:**\n```text\n{changed_files}\n```\n\n"
            f"**Результат тестов (`pytest` exit code {exit_code}):**\n"
            f"```text\n{test_output}\n```\n\n"
            f"**Комментарий агента:**\n{summary}"
        ),
    )
    gh.close_issue(issue_num)
    print(f"[Coder] Successfully resolved and closed issue #{issue_num} ({commit_sha}).")


def main() -> None:
    raw_keys = os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY") or ""
    keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
    if not keys:
        raise RuntimeError("GEMINI_API_KEY (or GEMINI_API_KEYS) environment variable is not set.")

    clients = [
        genai.Client(api_key=k, http_options=types.HttpOptions(api_version="v1beta"))
        for k in keys
    ]
    rotator = ModelRotator(clients)
    gh = GitHubClient()

    start_ts = time.monotonic()
    max_seconds = 10 * 60
    max_iterations = 3

    for iteration in range(1, max_iterations + 1):
        elapsed = time.monotonic() - start_ts
        if iteration > 1 and elapsed >= max_seconds:
            print(f"[Loop] Time budget reached ({elapsed:.0f}s), stopping cleanly.")
            break

        print(f"\n[Loop] Iteration {iteration}/{max_iterations} (elapsed {elapsed:.0f}s)")
        open_issues = gh.get_open_issues()
        if not open_issues:
            run_evaluator(rotator, gh)
        else:
            prev_num = open_issues[0]["number"]
            run_coder(rotator, gh, open_issues[0])
            still_open = [i["number"] for i in gh.get_open_issues()]
            if prev_num in still_open:
                print(f"[Loop] Issue #{prev_num} remained open, pausing loop.")
                break

        time.sleep(5)


if __name__ == "__main__":
    main()
