import bcrypt
import pytest

from market_valuation.auth import authorization
from market_valuation.auth.authorization import (
    LoginStatus,
    authenticate_user,
    create_new_user,
    get_hash,
    register_user,
)
from market_valuation.config import Config
from market_valuation.db import models
from market_valuation.db.crud import create_table, get_table
from market_valuation.db.main import get_db


@pytest.fixture
def db_session_obj(monkeypatch):
    """Session on the temporary DB; bcrypt with 4 rounds, no secrets read."""
    monkeypatch.setattr(authorization, "get_config", lambda: Config(ROUNDS="4"))
    authorization._bcrypt_rounds.cache_clear()
    with get_db() as db_session:
        yield db_session
    authorization._bcrypt_rounds.cache_clear()


def _insert_user(db_session, email: str, password: str = "Legacy123") -> None:
    row_dict = {
        "name": "Legacy",
        "email": email,
        "password": get_hash(password),
        "role": "user",
    }
    assert create_table(db_session, models.Users, [row_dict])[0]


def test_create_new_user_can_login():
    """Admin and user are saved and can log in with their role (real bcrypt)."""
    user_list = [
        ("Admin", "admin@example.com", "FakeAdmin1", "admin"),
        ("User", "user@example.com", "FakeUser1", "user"),
    ]
    with get_db() as db_session:
        for name, email, password, role in user_list:
            create_new_user(
                db=db_session, name=name, email=email, password=password, role=role
            )
        for name, email, password, role in user_list:
            result_obj = authenticate_user(db_session, email, password)
            assert result_obj.status == LoginStatus.OK
            assert (result_obj.user_name, result_obj.role) == (name, role)


def test_register_user_saves_normalized_user(db_session_obj):
    error = register_user(db_session_obj, " Mario ", "  Mario@X.IT ", "Secret123")
    assert error is None
    users_df = get_table(db_session_obj, models.Users)
    assert len(users_df) == 1
    user_series = users_df.iloc[0]
    assert (user_series["name"], user_series["email"]) == ("Mario", "mario@x.it")
    #: never admin, not even the first user
    assert user_series["role"] == "user"
    assert user_series["password"] != "Secret123"
    assert bcrypt.checkpw(b"Secret123", user_series["password"].encode())
    for email in ("mario@x.it", "Mario@X.IT", " MARIO@x.it "):
        result_obj = authenticate_user(db_session_obj, email, "Secret123")
        assert (result_obj.status, result_obj.role) == (LoginStatus.OK, "user")


@pytest.mark.parametrize("first_user", [True, False])
@pytest.mark.parametrize(
    ("name", "email", "password", "message"),
    [
        ("", "a@x.it", "Secret123", "Inserisci un nome"),
        ("   ", "a@x.it", "Secret123", "Inserisci un nome"),
        ("n" * 101, "a@x.it", "Secret123", "Inserisci un nome"),
        ("n", "", "Secret123", "email valido"),
        ("n", "a@x", "Secret123", "email valido"),
        ("n", "a b@x.it", "Secret123", "email valido"),
        ("n", "a@b@x.it", "Secret123", "email valido"),
        ("n", "a" * 96 + "@x.it", "Secret123", "email valido"),
        ("n", "a@x.it", "Secre12", "almeno 8 caratteri"),
        ("n", "a@x.it", "Secretpsw", "almeno un numero"),
        ("n", "a@x.it", "secret123", "lettera maiuscola"),
    ],
)
def test_register_user_invalid_input(
    db_session_obj, first_user, name, email, password, message
):
    if not first_user:
        _insert_user(db_session_obj, "other@x.it")
    assert message in register_user(db_session_obj, name, email, password)
    assert len(get_table(db_session_obj, models.Users)) == (0 if first_user else 1)


def test_register_user_length_limits(db_session_obj):
    email = "a" * 95 + "@x.it"
    assert len(email) == 100
    assert register_user(db_session_obj, "n" * 100, email, "Secret12") is None


@pytest.mark.parametrize("saved_email", ["mario@x.it", "Mario@X.it"])
@pytest.mark.parametrize("email", ["mario@x.it", "Mario@X.it", " MARIO@X.IT"])
def test_register_user_duplicate_email(db_session_obj, saved_email, email):
    """Also when the saved email has mixed case (users created by scripts)."""
    _insert_user(db_session_obj, saved_email)
    assert (
        register_user(db_session_obj, "n", email, "Secret123") == "Email già registrata"
    )
    assert len(get_table(db_session_obj, models.Users)) == 1


def test_register_user_db_error(db_session_obj, monkeypatch):
    monkeypatch.setattr(
        authorization, "create_table", lambda **kwargs: (False, "OperationalError")
    )
    error = register_user(db_session_obj, "n", "a@x.it", "Secret123")
    assert error == "Registrazione non riuscita, riprova più tardi"


def test_legacy_mixed_case_email_can_log_in(db_session_obj):
    _insert_user(db_session_obj, "Mario@X.it")
    result_obj = authenticate_user(db_session_obj, "Mario@X.it", "Legacy123")
    assert result_obj.status == LoginStatus.OK
