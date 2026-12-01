"""Authentication principal extraction and UUID parameter helpers."""

from __future__ import annotations

from dataclasses import dataclass
import uuid

from fastapi import Header, HTTPException, status


@dataclass(frozen=True, slots=True)
class Principal:
    """Authenticated tenant, subject, and ACL group context resolved from headers."""

    tenant: str
    subject: str
    groups: list[str]
    role: str = "user"

    @property
    def is_admin(self) -> bool:
        return self.role.lower() == "admin" or "admin" in {
            g.lower() for g in self.groups
        }


def get_principal(
    x_tenant_id: str = Header(default="default"),
    x_user_sub: str = Header(default="anonymous"),
    x_user_groups: str = Header(default="all"),
    x_user_role: str = Header(default="user"),
) -> Principal:
    """FastAPI dependency returning the request Principal from HTTP headers."""
    tenant = x_tenant_id.strip() or "default"
    subject = x_user_sub.strip() or "anonymous"
    groups = [g.strip() for g in x_user_groups.split(",") if g.strip()] or ["all"]
    role = x_user_role.strip() or "user"
    return Principal(tenant=tenant, subject=subject, groups=groups, role=role)


def parse_uuid(value: str, label: str = "id") -> uuid.UUID:
    """Parse a UUID path/body parameter or raise HTTP 400."""
    try:
        return uuid.UUID(value.strip())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label}: expected UUID.",
        ) from exc
