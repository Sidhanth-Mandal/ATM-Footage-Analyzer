from __future__ import annotations

from datetime import timedelta

from fastapi import APIRouter, Depends, Request
from sqlmodel import Session, select

from ... import audit
from ...db.models import PasswordResetRequest, User, UserPreference, now
from ...db.session import write_session
from .. import schemas as S
from .. import serial
from ..auth import LOCKOUT_FAILURES, LOCKOUT_MINUTES, create_token, hash_password, verify_password
from ..deps import APIError, admin, current_user, get_db, investigator, not_found

router = APIRouter()


@router.post("/auth/login", response_model=S.TokenOut, tags=["auth"])
def login(body: S.LoginIn, request: Request):
    ip = request.client.host if request.client else None
    with write_session() as s:
        u = s.exec(select(User).where(User.username == body.username)).first()
        if u and u.locked_until and u.locked_until > now():
            audit.append(
                s, "login_locked", user_id=u.id, role=u.role, object_type="user", object_id=u.id, details={"ip": ip}
            )
            raise_after = APIError(
                423, "LOCKED", f"too many failed attempts; try again after {LOCKOUT_MINUTES} minutes"
            )
        elif not u or not u.is_active or not verify_password(body.password, u.password_hash):
            if u:
                u.failed_logins += 1
                if u.failed_logins >= LOCKOUT_FAILURES:
                    u.locked_until = now() + timedelta(minutes=LOCKOUT_MINUTES)
                    u.failed_logins = 0
            audit.append(
                s,
                "login_failed",
                user_id=u.id if u else None,
                role=u.role if u else None,
                object_type="user",
                object_id=u.id if u else None,
                details={"username": body.username, "ip": ip},
            )
            raise_after = APIError(401, "BAD_CREDENTIALS", "invalid username or password")
        else:
            u.failed_logins, u.locked_until = 0, None
            token, exp = create_token(u.id, u.role)
            audit.append(s, "login", user_id=u.id, role=u.role, object_type="user", object_id=u.id, details={"ip": ip})
            return S.TokenOut(access_token=token, role=u.role, expires_at=exp, username=u.username, user_id=u.id)
    raise raise_after


@router.post("/auth/signup", response_model=S.TokenOut, tags=["auth"])
def signup(body: S.SignupIn, request: Request):
    """Self-service registration as investigator or admin."""
    ip = request.client.host if request.client else None
    with write_session() as s:
        if s.exec(select(User).where(User.username == body.username)).first():
            raise APIError(409, "EXISTS", "username already exists")
        nu = User(username=body.username, password_hash=hash_password(body.password), role=body.role)
        s.add(nu)
        s.flush()
        token, exp = create_token(nu.id, nu.role)
        audit.append(
            s,
            "signup",
            user_id=nu.id,
            role=nu.role,
            object_type="user",
            object_id=nu.id,
            details={"username": nu.username, "role": nu.role, "ip": ip},
        )
        return S.TokenOut(access_token=token, role=nu.role, expires_at=exp, username=nu.username, user_id=nu.id)


@router.get("/auth/me", response_model=S.UserOut, tags=["auth"])
def me(u: User = Depends(current_user), s: Session = Depends(get_db)):
    return serial.user(u, s)


@router.patch("/auth/preferences", response_model=S.UserOut, tags=["auth"])
def update_preferences(body: S.LanguagePatch, u: User = Depends(current_user)):
    with write_session() as s:
        pref = s.get(UserPreference, u.id)
        if not pref:
            pref = UserPreference(user_id=u.id, language=body.language)
            s.add(pref)
        else:
            pref.language = body.language
        audit.append(
            s,
            "preferences_updated",
            user_id=u.id,
            role=u.role,
            object_type="user",
            object_id=u.id,
            details={"language": body.language},
        )
        return serial.user(u, s)


@router.post("/auth/change-password", response_model=S.UserOut, tags=["auth"])
def change_own_password(body: S.PasswordChangeIn, u: User = Depends(admin)):
    """Admins can update their own password directly after verifying their current password."""
    with write_session() as s:
        target = s.get(User, u.id)
        if not target or not verify_password(body.current_password, target.password_hash):
            raise APIError(401, "BAD_CREDENTIALS", "current password is incorrect")
        target.password_hash = hash_password(body.new_password)
        target.failed_logins, target.locked_until = 0, None
        audit.append(
            s, "password_changed", user_id=u.id, role=u.role, object_type="user", object_id=u.id, details={"self": True}
        )
        return serial.user(target, s)


@router.post("/auth/password-reset-requests", response_model=S.PasswordResetRequestOut, tags=["auth"])
def create_password_reset_request(body: S.PasswordResetRequestIn, u: User = Depends(investigator)):
    """Investigator submits a password reset request for admin approval."""
    if u.role == "admin":
        raise APIError(400, "ADMIN_DIRECT_RESET", "admins can change their password directly in settings")
    with write_session() as s:
        existing = s.exec(
            select(PasswordResetRequest).where(
                PasswordResetRequest.user_id == u.id, PasswordResetRequest.status == "pending"
            )
        ).first()
        if existing:
            raise APIError(409, "PENDING_EXISTS", "you already have a pending password reset request")
        req = PasswordResetRequest(
            user_id=u.id,
            new_password_hash=hash_password(body.new_password),
            reason=body.reason.strip(),
            status="pending",
        )
        s.add(req)
        s.flush()
        audit.append(
            s,
            "password_reset_requested",
            user_id=u.id,
            role=u.role,
            object_type="password_reset_request",
            object_id=req.id,
            details={"reason": req.reason},
        )
        return serial.password_reset_request(s, req)


@router.get("/auth/password-reset-requests/mine", response_model=list[S.PasswordResetRequestOut], tags=["auth"])
def my_password_reset_requests(u: User = Depends(current_user), s: Session = Depends(get_db)):
    rows = s.exec(
        select(PasswordResetRequest)
        .where(PasswordResetRequest.user_id == u.id)
        .order_by(PasswordResetRequest.id.desc())
    ).all()
    return [serial.password_reset_request(s, r) for r in rows]


@router.get("/admin/password-reset-requests", response_model=list[S.PasswordResetRequestOut], tags=["users"])
def list_password_reset_requests(status: str | None = None, u: User = Depends(admin), s: Session = Depends(get_db)):
    q = select(PasswordResetRequest)
    if status in ("pending", "approved", "rejected"):
        q = q.where(PasswordResetRequest.status == status)
    rows = s.exec(q.order_by(PasswordResetRequest.id.desc())).all()
    # Keep pending requests at the top when listing all
    rows.sort(key=lambda r: (0 if r.status == "pending" else 1, -r.id))
    return [serial.password_reset_request(s, r) for r in rows]


@router.post(
    "/admin/password-reset-requests/{req_id}/approve", response_model=S.PasswordResetRequestOut, tags=["users"]
)
def approve_password_reset_request(req_id: int, body: S.PasswordResetReviewIn | None = None, u: User = Depends(admin)):
    note = (body.admin_note.strip() if body else "") or None
    with write_session() as s:
        req = s.get(PasswordResetRequest, req_id)
        if not req:
            raise not_found("password reset request")
        if req.status != "pending":
            raise APIError(409, "ALREADY_REVIEWED", f"request already {req.status}")
        target = s.get(User, req.user_id)
        if not target:
            raise not_found("user")
        target.password_hash = req.new_password_hash
        target.failed_logins, target.locked_until = 0, None
        req.status = "approved"
        req.reviewed_by = u.id
        req.reviewed_at = now()
        req.admin_note = note
        audit.append(
            s,
            "password_reset_approved",
            user_id=u.id,
            role=u.role,
            object_type="password_reset_request",
            object_id=req.id,
            details={"target_user_id": target.id, "target_username": target.username, "admin_note": note},
        )
        return serial.password_reset_request(s, req)


@router.post("/admin/password-reset-requests/{req_id}/reject", response_model=S.PasswordResetRequestOut, tags=["users"])
def reject_password_reset_request(req_id: int, body: S.PasswordResetReviewIn | None = None, u: User = Depends(admin)):
    note = (body.admin_note.strip() if body else "") or None
    with write_session() as s:
        req = s.get(PasswordResetRequest, req_id)
        if not req:
            raise not_found("password reset request")
        if req.status != "pending":
            raise APIError(409, "ALREADY_REVIEWED", f"request already {req.status}")
        req.status = "rejected"
        req.reviewed_by = u.id
        req.reviewed_at = now()
        req.admin_note = note
        audit.append(
            s,
            "password_reset_rejected",
            user_id=u.id,
            role=u.role,
            object_type="password_reset_request",
            object_id=req.id,
            details={"target_user_id": req.user_id, "admin_note": note},
        )
        return serial.password_reset_request(s, req)


@router.post("/auth/media-token", response_model=S.MediaTokenOut, tags=["auth"])
def media_token(u: User = Depends(current_user)):
    """Short-lived token for <img>/<video> URLs (?t=...), which cannot carry an Authorization header."""
    t, exp = create_token(u.id, u.role, scope="media")
    return S.MediaTokenOut(token=t, expires_at=exp)


@router.get("/users", response_model=list[S.UserOut], tags=["users"])
def list_users(u: User = Depends(admin), s: Session = Depends(get_db)):
    return [serial.user(x) for x in s.exec(select(User).order_by(User.id)).all()]


@router.get("/users/directory", response_model=list[S.UserOut], tags=["users"])
def directory(u: User = Depends(current_user), s: Session = Depends(get_db)):
    """Names and roles only, so case pages can show who did what."""
    return [serial.user(x) for x in s.exec(select(User).order_by(User.id)).all()]


@router.post("/users", response_model=S.UserOut, tags=["users"])
def create_user(body: S.UserIn, u: User = Depends(admin)):
    with write_session() as s:
        if s.exec(select(User).where(User.username == body.username)).first():
            raise APIError(409, "EXISTS", "username already exists")
        nu = User(username=body.username, password_hash=hash_password(body.password), role=body.role)
        s.add(nu)
        s.flush()
        audit.append(
            s,
            "user_created",
            user_id=u.id,
            role=u.role,
            object_type="user",
            object_id=nu.id,
            details={"username": nu.username, "role": nu.role},
        )
        return serial.user(nu)


@router.patch("/users/{user_id}", response_model=S.UserOut, tags=["users"])
def patch_user(user_id: int, body: S.UserPatch, u: User = Depends(admin)):
    with write_session() as s:
        t = s.get(User, user_id)
        if not t:
            raise not_found("user")
        changes = {}
        if body.role is not None and body.role != t.role:
            if t.id == u.id and body.role != "admin":
                raise APIError(400, "SELF_DEMOTE", "admins cannot remove their own admin role")
            changes["role"] = [t.role, body.role]
            t.role = body.role
        if body.is_active is not None and body.is_active != t.is_active:
            if t.id == u.id and not body.is_active:
                raise APIError(400, "SELF_DISABLE", "admins cannot deactivate themselves")
            changes["is_active"] = [t.is_active, body.is_active]
            t.is_active = body.is_active
        if body.password:
            t.password_hash = hash_password(body.password)
            t.failed_logins, t.locked_until = 0, None
            changes["password"] = "reset"
        audit.append(s, "user_updated", user_id=u.id, role=u.role, object_type="user", object_id=t.id, details=changes)
        return serial.user(t)
