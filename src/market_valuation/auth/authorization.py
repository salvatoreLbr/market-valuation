import re
from dataclasses import dataclass
from enum import Enum
from functools import cache

import bcrypt
from sqlalchemy import func, select
from sqlalchemy.orm.session import Session

from market_valuation.config import get_config
from market_valuation.db.crud import (
    create_table,
    get_table,
)
from market_valuation.db.models import Users

#: bcrypt cost used when ROUNDS is not configured
DEFAULT_BCRYPT_ROUNDS = 12


#: Minimal check: something@domain.tld, without spaces
EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
#: Length of the name and email columns
USER_FIELD_MAX_CHARS = 100

#: bcrypt only uses the first 72 bytes of the password
BCRYPT_MAX_BYTES = 72


@cache
def _bcrypt_rounds() -> int:
    """bcrypt cost (log2 of the iterations), read on first use from the secrets."""
    rounds = get_config().ROUNDS
    return int(rounds) if rounds else DEFAULT_BCRYPT_ROUNDS


def _password_bytes(phrase: str) -> bytes:
    """UTF-8 bytes truncated to 72 bytes, as passlib did: hashes created
    with passlib keep verifying, and bcrypt>=5 doesn't raise on long input."""
    return phrase.encode("utf-8")[:BCRYPT_MAX_BYTES]


def verify_hash(plain_phrase: str, hashed_phrase: str | None) -> bool:
    """Check a password against a bcrypt hash ($2a$/$2b$/$2y$); False if the
    stored hash is missing or malformed."""
    if not hashed_phrase:
        return False
    try:
        return bcrypt.checkpw(
            _password_bytes(plain_phrase), hashed_phrase.encode("utf-8")
        )
    except ValueError:
        return False


def get_hash(phrase: str) -> str:
    salt = bcrypt.gensalt(rounds=_bcrypt_rounds())
    return bcrypt.hashpw(_password_bytes(phrase), salt).decode("utf-8")


class LoginStatus(Enum):
    OK = "ok"
    NO_USERS = "no_users"
    UNKNOWN_EMAIL = "unknown_email"
    WRONG_PASSWORD = "wrong_password"


@dataclass(frozen=True)
class LoginResult:
    """Outcome of a login attempt; user fields are set only when OK."""

    status: LoginStatus
    user_name: str | None = None
    user_id: int | None = None
    role: str | None = None


def normalize_email(email: str) -> str:
    return email.strip().lower()


def authenticate_user(db: Session, email: str, password: str) -> LoginResult:
    """Check email and password (no UI: the login page handles the result)."""
    #: Check if there is at least one user
    if get_table(db_session=db, model=Users, limit=1).empty:
        return LoginResult(LoginStatus.NO_USERS)
    #: Get the user with this email (if exists)
    users_df = get_table(db_session=db, model=Users, filter_dict={"email": email})
    if users_df.empty:
        #: Self-registered users are saved with the normalized email
        email = normalize_email(email)
        users_df = get_table(db_session=db, model=Users, filter_dict={"email": email})
    idx_email_series = users_df.email == email
    if idx_email_series.sum() != 1:
        return LoginResult(LoginStatus.UNKNOWN_EMAIL)
    user_series = users_df.loc[idx_email_series].iloc[0]
    if not verify_hash(password, user_series["password"]):
        return LoginResult(LoginStatus.WRONG_PASSWORD)
    return LoginResult(
        status=LoginStatus.OK,
        user_name=user_series["name"],
        user_id=int(user_series["id"]),
        role="admin" if user_series["role"] == "admin" else "user",
    )


def check_rules_password(psw: str) -> tuple[bool, str]:
    error_in_psw = False
    type_response = "passwordchanged"
    if len(psw) < 8:
        # "La password deve essere lunga almeno 8 caratteri"
        type_response = "La password deve essere lunga almeno 8 caratteri"
        error_in_psw = True
    elif re.search("[0-9]", psw) is None:
        # "La password deve contenere almeno un numero"
        type_response = "La password deve contenere almeno un numero"
        error_in_psw = True
    elif re.search("[A-Z]", psw) is None:
        # "La password deve contenere almeno una lettera maiuscola"
        type_response = "La password deve contenere almeno una lettera maiuscola"
        error_in_psw = True

    return error_in_psw, type_response


def create_new_user(
    db: Session, name: str, email: str, password: str, role: str
) -> str:
    if not get_table(db_session=db, model=Users, limit=1).empty:
        #: Check if email is already used
        users_df = get_table(db_session=db, model=Users, filter_dict={"email": email})
        if not users_df.empty:
            raise Exception("!!! Email already used !!!")
        else:
            error_in_psw, type_response = check_rules_password(psw=password)
            if error_in_psw:
                raise Exception(
                    f"!!! Password not valid for this reason: {type_response} !!!"
                )
    else:
        print("Users table not set yet")
    create_table(
        db_session=db,
        model=Users,
        info=[
            {"name": name, "email": email, "password": get_hash(password), "role": role}
        ],
    )


def register_user(db: Session, name: str, email: str, password: str) -> str | None:
    """Self-registration from the webapp: the role is always ``user``.

    Unlike ``create_new_user`` (scripts), the password rules apply to the
    first user too. Returns the error message for the user, None if created.
    """
    name, email = name.strip(), normalize_email(email)
    if not name or len(name) > USER_FIELD_MAX_CHARS:
        return f"Inserisci un nome (massimo {USER_FIELD_MAX_CHARS} caratteri)"
    if len(email) > USER_FIELD_MAX_CHARS or not EMAIL_PATTERN.fullmatch(email):
        return "Inserisci un indirizzo email valido"
    error_in_psw, type_response = check_rules_password(psw=password)
    if error_in_psw:
        return type_response
    #: Also against the legacy users saved with a mixed-case email
    if db.scalar(select(Users.id).where(func.lower(Users.email) == email).limit(1)):
        return "Email già registrata"
    created, _ = create_table(
        db_session=db,
        model=Users,
        info=[
            {
                "name": name,
                "email": email,
                "password": get_hash(password),
                "role": "user",
            }
        ],
    )
    return None if created else "Registrazione non riuscita, riprova più tardi"
