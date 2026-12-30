"""Capability and resource descriptors for ThinkFrame AI connectors."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .permissions import Permission


@dataclass
class Capability:
    name: str
    description: str
    permission: Permission
    parameters: dict[str, str] = field(default_factory=dict)
    requires_auth: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "permission": self.permission.value,
            "parameters": self.parameters,
            "requires_auth": self.requires_auth,
        }


@dataclass
class ConnectorResource:
    provider: str
    resource_type: str
    id: str
    title: str
    url: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
