from fastapi import Depends, HTTPException, Request

from eval_entity_registry.config import settings


def check_writable():
    if settings.read_only:
        raise HTTPException(status_code=405, detail="Write operations disabled in read-only mode")


def invalidate_resolver(request: Request) -> None:
    svc = getattr(request.app.state, "resolution_service", None)
    if svc is not None:
        svc.invalidate_resolver()


writable = [Depends(check_writable)]
