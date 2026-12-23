"""Document-level access checks applied before retrieval."""

from app.auth import AuthUser
from app.models import Document


def can_access_document(user: AuthUser, document: Document) -> bool:
    """Return whether a document may enter this user's retrieval pipeline."""

    if user.role == "admin":
        return True
    if document.classification == "public":
        return True
    if user.username in document.allowed_users:
        return True
    if user.department in document.allowed_departments:
        return True
    if "all" in document.allowed_departments and document.classification == "internal":
        return True
    return False
