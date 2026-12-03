import os
from typing import Any
import requests


class GitHubClient:
    def __init__(self) -> None:
        self.token = os.environ["GITHUB_TOKEN"]
        self.repo = os.environ["GITHUB_REPOSITORY"]
        self.base_url = f"https://api.github.com/repos/{self.repo}"
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            }
        )

    def get_open_issues(self) -> list[dict[str, Any]]:
        resp = self.session.get(
            f"{self.base_url}/issues",
            params={"state": "open", "sort": "created", "direction": "asc", "per_page": 30},
            timeout=30,
        )
        resp.raise_for_status()
        issues = []
        for item in resp.json():
            # GitHub API /issues возвращает также Pull Requests — отфильтровываем их
            if "pull_request" in item:
                continue
            labels = {lbl["name"] for lbl in item.get("labels", [])}
            if "autopilot-failed" in labels:
                continue
            issues.append(item)
        return issues

    def get_issue(self, issue_number: int) -> dict[str, Any]:
        resp = self.session.get(f"{self.base_url}/issues/{issue_number}", timeout=30)
        resp.raise_for_status()
        return resp.json()

    def create_issue(
        self, title: str, body: str, labels: list[str] | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"title": title, "body": body}
        if labels:
            payload["labels"] = labels
        resp = self.session.post(f"{self.base_url}/issues", json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def comment_issue(self, issue_number: int, body: str) -> None:
        resp = self.session.post(
            f"{self.base_url}/issues/{issue_number}/comments",
            json={"body": body},
            timeout=30,
        )
        resp.raise_for_status()

    def add_labels(self, issue_number: int, labels: list[str]) -> None:
        resp = self.session.post(
            f"{self.base_url}/issues/{issue_number}/labels",
            json={"labels": labels},
            timeout=30,
        )
        resp.raise_for_status()

    def close_issue(self, issue_number: int) -> None:
        resp = self.session.patch(
            f"{self.base_url}/issues/{issue_number}",
            json={"state": "closed"},
            timeout=30,
        )
        resp.raise_for_status()
