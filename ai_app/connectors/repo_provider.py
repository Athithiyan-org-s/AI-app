"""Shared repository-provider abstraction for GitHub and GitLab connectors."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .base import ConnectorPlugin


class RepositoryProvider(ConnectorPlugin, ABC):
    """Unified interface for Git-hosting connectors (GitHub, GitLab) used by the dev agent."""

    @abstractmethod
    def list_repositories(self, query: str = "", limit: int = 25) -> list[dict[str, Any]]:
        """List accessible repositories/projects."""

    @abstractmethod
    def list_branches(self, repo: str) -> list[str]:
        """List branches for a repository."""

    @abstractmethod
    def get_file_content(self, repo: str, path: str, ref: str = "main") -> dict[str, Any]:
        """Fetch file contents from the remote repository."""

    @abstractmethod
    def list_issues(self, repo: str, state: str = "opened") -> list[dict[str, Any]]:
        """List issues for a repository."""

    @abstractmethod
    def list_change_requests(self, repo: str, state: str = "open") -> list[dict[str, Any]]:
        """List Pull Requests (GitHub) or Merge Requests (GitLab)."""

    @abstractmethod
    def list_ci_runs(self, repo: str, limit: int = 10) -> list[dict[str, Any]]:
        """List CI/CD workflow runs or pipelines."""
