from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.communication.config import CommConfig
from app.communication.perception import PerceptionService
from app.knowledge.promises import PromiseService
from app.knowledge.service import KnowledgeService


@dataclass
class CommServices:
    """Bundle of communication/knowledge services sharing one config."""

    config: CommConfig
    knowledge: KnowledgeService
    promises: PromiseService
    perception: PerceptionService

    @classmethod
    def from_config(cls, config: CommConfig | None = None) -> "CommServices":
        cfg = config or CommConfig.from_settings()
        knowledge = KnowledgeService(
            persistent=cfg.persistent_memory and cfg.enabled,
            hearsay_decay=cfg.hearsay_decay,
            min_confidence=cfg.hearsay_min_confidence,
            max_hops=cfg.max_hops,
        )
        promises = PromiseService(persistent=cfg.persistent_memory and cfg.enabled)
        perception = PerceptionService(knowledge, config=cfg)
        return cls(
            config=cfg,
            knowledge=knowledge,
            promises=promises,
            perception=perception,
        )


_default_services: CommServices | None = None


def default_comm_services() -> CommServices:
    global _default_services
    if _default_services is None:
        _default_services = CommServices.from_config()
    return _default_services


def reset_default_comm_services() -> None:
    global _default_services
    _default_services = None


def set_session_services(session: Session, services: CommServices) -> None:
    """Attach services to a SQLAlchemy session so executors can share engine config."""
    session.info["comm_services"] = services


def services_for_session(session: Session) -> CommServices:
    services = session.info.get("comm_services")
    if isinstance(services, CommServices):
        return services
    return default_comm_services()
