import os
import subprocess
import sys
import time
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
)

PRIMARY_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
CANDIDATE_MODELS = list(
    dict.fromkeys(
        [
            PRIMARY_MODEL,
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-4-argon",
            "gemini-flash-latest",
        ]
    )
)
ACTIVE_MODEL = CANDIDATE_MODELS[0]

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
    "- Never commit files larger than 25 MB."
)


def run_git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        check=check,
    )


def call_llm(
    client: genai.Client,
    contents: list[types.Content],
    system_instruction: str,
    declarations: list[dict[str, Any]],
) -> types.GenerateContentResponse:
    """Вызов Gemini с авто-переключением на запасные модели при 503/429."""
    global ACTIVE_MODEL
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[types.Tool(function_declarations=declarations)],
    )

    models_to_try = [ACTIVE_MODEL] + [m for m in CANDIDATE_MODELS if m != ACTIVE_MODEL]
    last_exc: Exception | None = None

    for model_name in models_to_try:
        delay = 5
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                ACTIVE_MODEL = model_name
                return resp
            except errors.APIError as exc:
                last_exc = exc
                if exc.code == 404:
                    print(f"[LLM] Model {model_name} unavailable (404), trying next...")
                    break
                if exc.code in (429, 500, 503):
                    if attempt < 2:
                        print(f"[LLM] {model_name} error ({exc.code}), retrying in {delay}s...")
                        time.sleep(delay)
                        delay *= 2
                    else:
                        print(f"[LLM] {model_name} still busy ({exc.code}), switching model...")
                else:
                    raise

    assert last_exc is not None
    raise last_exc


def _dispatch_tool(name: str, args: dict[str, Any]) -> str:
    if name == "list_files":
        return list_files(args.get("directory", "."))
    if name == "read_file":
        return read_file(
            args["path"],
            int(args.get("start_line", 1)),
            int(args.get("end_line", 400)),
        )
    if name == "write_file":
        return write_file(args["path"], args["content"])
    if name == "delete_file":
        return delete_file(args["path"])
    if name == "run_python":
        return run_python_script(args["script"], args.get("args", ""))
    if name == "run_tests":
        return run_tests_tool(args.get("args", ""))
    return f"Error: unknown tool '{name}'"


def run_evaluator(client: genai.Client, gh: GitHubClient) -> None:
    print("[Evaluator] No open issues found. Analyzing repository & metrics...")
    prepare_dev_branch()

    system_instruction = (
        "You are an autonomous Kaggle Grandmaster & Principal ML Engineer (Evaluator/Critic).\n"
        f"{HACKATHON_CONTEXT}\n\n"
        "Inspect the repository (list_files, read_file) and optionally run evaluate.py via run_python "
        "to check current validation metrics. Then propose ONE concrete, high-impact improvement "
        "(e.g. new lag/rolling/ratio features, class imbalance handling, probability calibration, "
        "better bilingual RU+KZ engineer demo UX, or unit tests for leakage prevention) via `propose_issue`."
    )
    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=(
                        "Inspect the current solution on branch autopilot-dev and propose ONE "
                        "high-impact ML or demo improvement as a GitHub Issue."
                    )
                )
            ],
        )
    ]

    for _ in range(12):
        resp = call_llm(client, contents, system_instruction, EVALUATOR_DECLARATIONS)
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


def _run_coder_turns(
    client: genai.Client,
    contents: list[types.Content],
    system_instruction: str,
    max_turns: int,
) -> str:
    last_text = ""
    for _ in range(max_turns):
        resp = call_llm(client, contents, system_instruction, CODER_DECLARATIONS)
        if not resp.candidates or not resp.candidates[0].content:
            break

        contents.append(resp.candidates[0].content)
        if resp.text:
            last_text = resp.text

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


def run_coder(client: genai.Client, gh: GitHubClient, issue: dict[str, Any]) -> None:
    issue_num = issue["number"]
    issue_title = issue["title"]
    issue_body = issue.get("body") or "(no description)"
    print(f"[Coder] Working on issue #{issue_num}: {issue_title}")

    base_commit = prepare_dev_branch()

    system_instruction = (
        "You are an autonomous Senior ML Engineer & Python Developer (Coder).\n"
        f"{HACKATHON_CONTEXT}\n\n"
        "Workflow:\n"
        "1. Inspect files with `list_files` and `read_file` first (check CSV headers, baseline/, evaluate.py, validate.py).\n"
        "2. Implement clean, modular code using `write_file`.\n"
        "3. Run training/validation scripts via `run_python` and write unit tests.\n"
        "4. Always verify with `run_tests` (pytest) before finishing."
    )

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=(
                        f"GitHub Issue #{issue_num}: {issue_title}\n\n"
                        f"Description:\n{issue_body}\n\n"
                        "Implement this step completely and verify with scripts and pytest."
                    )
                )
            ],
        )
    ]

    summary = _run_coder_turns(client, contents, system_instruction, max_turns=20)

    exit_code, test_output = execute_pytest("-q")
    passed = exit_code in (0, 5)

    if not passed:
        for attempt in range(1, MAX_FIX_ATTEMPTS + 1):
            print(f"[Coder] Tests failed (code {exit_code}). Fix attempt {attempt}/{MAX_FIX_ATTEMPTS}...")
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=(
                                f"Tests failed (attempt {attempt}/{MAX_FIX_ATTEMPTS}) with exit code {exit_code}.\n"
                                f"Pytest output:\n```\n{test_output}\n```\n"
                                "Analyze the failure, fix the code/tests using `write_file`, and verify."
                            )
                        )
                    ],
                )
            )
            summary = _run_coder_turns(client, contents, system_instruction, max_turns=10)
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
            (
                "### ℹ️ Изменения не внесены\n\n"
                f"{summary}"
            ),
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
            f"- **Модель:** `{ACTIVE_MODEL}`\n\n"
            f"**Изменённые файлы:**\n```text\n{changed_files}\n```\n\n"
            f"**Результат тестов (`pytest` exit code {exit_code}):**\n"
            f"```text\n{test_output}\n```\n\n"
            f"**Комментарий агента:**\n{summary}"
        ),
    )
    gh.close_issue(issue_num)
    print(f"[Coder] Successfully resolved and closed issue #{issue_num} ({commit_sha}).")


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    gh = GitHubClient()

    open_issues = gh.get_open_issues()
    if not open_issues:
        run_evaluator(client, gh)
    else:
        run_coder(client, gh, open_issues[0])


if __name__ == "__main__":
    main()
