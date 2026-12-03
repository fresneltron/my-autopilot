import json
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
    run_tests_tool,
    write_file,
)

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
DEV_BRANCH = "autopilot-dev"
MAX_FIX_ATTEMPTS = 3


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
    """Вызов Gemini через официальный google-genai SDK с повторами при 429/503."""
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[types.Tool(function_declarations=declarations)],
        temperature=0.2,
    )
    delay = 5
    for attempt in range(5):
        try:
            return client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=config,
            )
        except errors.APIError as exc:
            if exc.code in (429, 500, 503) and attempt < 4:
                print(f"[LLM] Rate limit/transient error ({exc.code}), retrying in {delay}s...")
                time.sleep(delay)
                delay *= 2
            else:
                raise
    raise RuntimeError("Unreachable")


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
    if name == "run_tests":
        return run_tests_tool(args.get("args", ""))
    return f"Error: unknown tool '{name}'"


def run_evaluator(client: genai.Client, gh: GitHubClient) -> None:
    print("[Evaluator] No open issues found. Analyzing repository for improvements...")
    system_instruction = (
        "You are an autonomous Principal Software Engineer (Evaluator/Critic). "
        "Inspect the repository using list_files and read_file, find the most valuable "
        "realistic improvement (e.g., missing unit tests, bug fix, input validation, "
        "refactoring, edge-case handling, or small useful feature), and submit it by "
        "calling `propose_issue`. Do not propose trivial formatting-only changes."
    )
    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=(
                        "Analyze the current repository and propose ONE concrete, "
                        "self-contained engineering task that can be implemented and verified with pytest."
                    )
                )
            ],
        )
    ]

    for _ in range(12):
        resp = call_llm(client, contents, system_instruction, EVALUATOR_DECLARATIONS)
        if not resp.candidates or not resp.candidates[0].content:
            break

        model_content = resp.candidates[0].content
        contents.append(model_content)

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
                )
            )

        contents.append(types.Content(role="tool", parts=tool_parts))

    print("[Evaluator] Finished without proposing an issue.")


def prepare_dev_branch() -> str:
    run_git("fetch", "origin")
    remote_check = run_git(
        "show-ref", "--verify", "--quiet", f"refs/remotes/origin/{DEV_BRANCH}", check=False
    )
    if remote_check.returncode == 0:
        run_git("checkout", "-B", DEV_BRANCH, f"origin/{DEV_BRANCH}")
    else:
        run_git("checkout", "-B", DEV_BRANCH)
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

        model_content = resp.candidates[0].content
        contents.append(model_content)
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
                )
            )

        contents.append(types.Content(role="tool", parts=tool_parts))
    return last_text


def run_coder(client: genai.Client, gh: GitHubClient, issue: dict[str, Any]) -> None:
    issue_num = issue["number"]
    issue_title = issue["title"]
    issue_body = issue.get("body") or "(no description)"
    print(f"[Coder] Working on issue #{issue_num}: {issue_title}")

    base_commit = prepare_dev_branch()

    system_instruction = (
        "You are an autonomous Senior Python Developer (Coder). "
        "Your goal is to resolve the given GitHub Issue in the repository.\n"
        "Rules:\n"
        "1. Inspect the codebase with `list_files` and `read_file` first.\n"
        "2. Implement clean, minimal, well-tested changes using `write_file`.\n"
        "3. Write or update pytest unit tests covering your changes.\n"
        "4. Run `run_tests` to verify everything passes.\n"
        "5. Do not modify `.github/` or `autopilot/` unless explicitly asked in the issue."
    )

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=(
                        f"GitHub Issue #{issue_num}: {issue_title}\n\n"
                        f"Description:\n{issue_body}\n\n"
                        "Please implement the solution and verify with pytest."
                    )
                )
            ],
        )
    ]

    summary = _run_coder_turns(client, contents, system_instruction, max_turns=15)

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
                                "Analyze the failure, fix the code or tests using `write_file`, and re-run `run_tests`."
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
                "Агент проанализировал задачу, но не изменил ни одного файла.\n\n"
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
            f"- **Модель:** `{MODEL_NAME}`\n\n"
            f"**Изменённые файлы:**\n```text\n{changed_files}\n```\n\n"
            f"**Результат тестов (`pytest` exit code {exit_code}):**\n"
            f"```text\n{test_output}\n```\n\n"
            f"**Комментарий агента:**\n{summary}"
        ),
    )
    gh.close_issue(issue_num)
    print(f"[Coder] Successfully resolved and closed issue #{issue_num} ({commit_sha}).")


def select_target_issue(gh: GitHubClient) -> dict[str, Any] | None:
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    event_path = os.environ.get("GITHUB_EVENT_PATH", "")

    if event_name == "issues" and event_path and os.path.exists(event_path):
        with open(event_path, encoding="utf-8") as f:
            payload = json.load(f)
        issue = payload.get("issue")
        if issue and issue.get("state") == "open":
            return gh.get_issue(issue["number"])

    open_issues = gh.get_open_issues()
    return open_issues[0] if open_issues else None


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    # v1beta обязателен для алиасов вроде gemini-flash-latest в новых версиях google-genai
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    gh = GitHubClient()

    target_issue = select_target_issue(gh)
    if target_issue is None:
        run_evaluator(client, gh)
    else:
        run_coder(client, gh, target_issue)


if __name__ == "__main__":
    main()
