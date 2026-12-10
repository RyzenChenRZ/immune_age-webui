"""Shared application errors."""

from __future__ import annotations

from dataclasses import dataclass


class ArtifactError(RuntimeError):
    """Raised when model artifacts are missing, corrupt or incompatible."""


@dataclass(frozen=True)
class FieldIssue:
    key: str
    code: str
    message_zh: str
    message_en: str

    def as_dict(self) -> dict[str, str]:
        return {
            "key": self.key,
            "code": self.code,
            "message_zh": self.message_zh,
            "message_en": self.message_en,
        }


class InputValidationError(ValueError):
    def __init__(self, issues: list[FieldIssue]):
        self.issues = issues
        super().__init__("; ".join(issue.message_en for issue in issues))
