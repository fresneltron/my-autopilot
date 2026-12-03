import os
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path.cwd().resolve()
IGNORED_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"}
PROTECTED_PREFIXES = (".git/", ".github/")


def _safe_path(rel_path: str, allow_protected: bool = False) -> Path:
    clean = rel_path.lstrip("/").strip()
    target = (REPO_ROOT / clean).resolve()
    if not target.is_relative_to(REPO_ROOT):
        raise ValueError(f"Access denied outside repository: {rel_path}")
    rel_posix = target.relative_to(REPO_ROOT).as_posix()
    if not allow_protected and (
        rel_posix.startswith(PROTECTED_PREFIXES) or rel_posix in {".git", ".github"}
    ):
        raise ValueError(f"Modifying protected path is forbidden: {rel_posix}")
    return target


def list_files(directory: str = ".") -> str:
    try:
        base = _safe_path(directory, allow_protected=True)
    except ValueError as e:
        return f"Error: {e}"

    if not base.exists():
        return f"Error: directory '{directory}' does not exist."

    results: list[str] = []
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
        for f in sorted(files):
            p = Path(root) / f
            results.append(p.relative_to(REPO_ROOT).as_posix())
            if len(results) >= 300:
                results.append("... (truncated at 300 files)")
                return "\n".join(results)
    return "\n".join(results) if results else "(empty directory)"


def read_file(path: str, start_line: int = 1, end_line: int = 400) -> str:
    try:
        target = _safe_path(path, allow_protected=True)
    except ValueError as e:
        return f"Error: {e}"

    if not target.is_file():
        return f"Error: file '{path}' not found."

    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception as e:
        return f"Error reading file: {e}"

    start = max(1, start_line)
    end = min(len(lines), max(start, end_line))
    numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
    content = "\n".join(numbered)
    if len(content) > 30000:
        content = content[:30000] + "\n... (output truncated)"
    return f"File: {path} (lines {start}-{end} of {len(lines)})\n" + content


def write_file(path: str, content: str) -> str:
    try:
        target = _safe_path(path, allow_protected=False)
    except ValueError as e:
        return f"Error: {e}"

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Successfully wrote {len(content)} chars to {path}."


def delete_file(path: str) -> str:
    try:
        target = _safe_path(path, allow_protected=False)
    except ValueError as e:
        return f"Error: {e}"

    if not target.exists():
        return f"File '{path}' does not exist."
    if target.is_dir():
        return f"Error: '{path}' is a directory."
    target.unlink()
    return f"Successfully deleted {path}."


def execute_pytest(extra_args: str = "") -> tuple[int, str]:
    cmd = ["pytest"]
    if extra_args.strip():
        cmd.extend(extra_args.strip().split())
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = (proc.stdout + "\n" + proc.stderr).strip()
        if len(output) > 6000:
            output = "... (truncated)\n" + output[-6000:]
        return proc.returncode, output or "(no output)"
    except subprocess.TimeoutExpired:
        return 124, "Error: pytest timed out after 120 seconds."
    except FileNotFoundError:
        return 127, "Error: pytest executable not found."


def run_tests_tool(args: str = "") -> str:
    code, output = execute_pytest(args)
    return f"Exit code: {code}\n{output}"


CODER_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "list_files",
        "description": "List files in the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Relative directory path (default '.').",
                }
            },
        },
    },
    {
        "name": "read_file",
        "description": "Read a file with line numbers.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path."},
                "start_line": {"type": "integer", "description": "1-based start line."},
                "end_line": {"type": "integer", "description": "1-based end line."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a file in the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path."},
                "content": {"type": "string", "description": "Complete file content."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "delete_file",
        "description": "Delete a file from the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path."}
            },
            "required": ["path"],
        },
    },
    {
        "name": "run_tests",
        "description": "Run pytest in the repository root and return exit code and output.",
        "parameters": {
            "type": "object",
            "properties": {
                "args": {"type": "string", "description": "Optional pytest args, e.g. '-v'."}
            },
        },
    },
]

EVALUATOR_DECLARATIONS: list[dict[str, Any]] = [
    CODER_DECLARATIONS[0],  # list_files
    CODER_DECLARATIONS[1],  # read_file
    {
        "name": "propose_issue",
        "description": "Submit a concrete, actionable GitHub Issue to improve the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short descriptive issue title."},
                "body": {
                    "type": "string",
                    "description": "Detailed Markdown specification, acceptance criteria, and files involved.",
                },
            },
            "required": ["title", "body"],
        },
    },
]
