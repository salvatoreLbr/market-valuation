"""Password hashing (bcrypt called directly) and authenticate_user -> LoginResult,
on SQLite with real bcrypt hashes."""

import dataclasses

import bcrypt
import pytest

from market_valuation.auth import authorization
from market_valuation.auth.authorization import (
    DEFAULT_BCRYPT_ROUNDS,
    LoginResult,
    LoginStatus,
    authenticate_user,
    get_hash,
    verify_hash,
)
from market_valuation.config import Config
from market_valuation.db import models
from market_valuation.db.crud import create_table
from market_valuation.db.main import get_db

LONG_PASSWORD = "L" * 72 + "tail-ignored-by-bcrypt"

#: Generated with passlib 1.7.4 + bcrypt 4.0.1 (isolated venv), rounds=4:
#: bcrypt.using(rounds=4, ident=...).hash(password)
PASSLIB_HASH_LIST = [
    ("Secret123", "$2b$04$912UV/yMJQuQcPWj5Y81iOfD8NrAfStma8OVdYLvl.eVrO8JGrGHC"),
    ("pàsswörd€", "$2b$04$R9NWKvMa0Qm/DRWQ2hvVMuBlO/Gx8bOdtRb71icAsv78JRdAFi6XC"),
    (LONG_PASSWORD, "$2b$04$FJjmhZOsbdzj3GpF5fVR2.8TdiN.Ky/TEWfmZoXnku2ZaqvT3Ndku"),
    ("Secret123", "$2a$04$vcqOV6TdRhgM/wNW7V5Yfe8UQmJ0PW0kbffjwExApPJZwcpFSfIRC"),
    ("pàsswörd€", "$2a$04$4CoZyQqu2a8bzBb5l7ZLgetRn4STKUTOWpsuC5iGtk3e2CNEtTmn."),
    (LONG_PASSWORD, "$2a$04$b2nMxwOW9u40kFjFmjOS..qjqyYtqNq/RJ2wUF5SRRFL0rwJLobbK"),
]


@pytest.fixture
def rounds_config(monkeypatch):
    """Set ROUNDS in the config; the rounds cache is cleared before and after."""

    def _set(rounds):
        monkeypatch.setattr(authorization, "get_config", lambda: Config(ROUNDS=rounds))
        authorization._bcrypt_rounds.cache_clear()

    yield _set
    authorization._bcrypt_rounds.cache_clear()


@pytest.fixture
def low_rounds(rounds_config):
    """bcrypt with 4 rounds (fast)."""
    rounds_config("4")


def _cost(hashed: str) -> int:
    return int(hashed.split("$")[2])


#########################
#### Rounds #############
#########################
@pytest.mark.parametrize(
    ("rounds", "expected"), [(5, 5), ("6", 6), ("", 12), (None, 12)]
)
def test_rounds_from_config_and_default(rounds_config, rounds, expected):
    rounds_config(rounds)
    assert authorization._bcrypt_rounds() == expected
    hashed = get_hash("Secret123")
    assert hashed.startswith("$2b$") and _cost(hashed) == expected
    assert DEFAULT_BCRYPT_ROUNDS == 12


def test_rounds_read_once(rounds_config, monkeypatch):
    call_list = []

    def _config():
        call_list.append(1)
        return Config(ROUNDS=4)

    rounds_config(4)
    monkeypatch.setattr(authorization, "get_config", _config)
    authorization._bcrypt_rounds.cache_clear()
    get_hash("a")
    get_hash("b")
    assert len(call_list) == 1


#########################
#### Hash / verify ######
#########################
@pytest.mark.parametrize(
    "password", ["Secret123", "pàsswörd€", "日本語パスワード", "emoji 🔐🔑", " spaces "]
)
def test_hash_round_trip(low_rounds, password):
    hashed = get_hash(password)
    assert isinstance(hashed, str)
    assert hashed != password and hashed.startswith("$2b$04$") and len(hashed) == 60
    assert verify_hash(password, hashed)
    assert not verify_hash(password + "x", hashed)
    assert not verify_hash(password.upper() + "!", hashed)
    #: random salt: two hashes differ, both verify
    other_hashed = get_hash(password)
    assert other_hashed != hashed and verify_hash(password, other_hashed)


def test_long_passwords_truncated_to_72_bytes(low_rounds):
    hashed = get_hash(LONG_PASSWORD)  # bcrypt 5 would raise without truncation
    assert verify_hash(LONG_PASSWORD, hashed)
    assert verify_hash("L" * 72 + "completely different tail", hashed)
    assert verify_hash("L" * 72, hashed)
    assert not verify_hash("L" * 71, hashed)
    assert not verify_hash("L" * 71 + "X" + "tail", hashed)
    #: very long input
    assert verify_hash("p" * 10_000, get_hash("p" * 5_000))


def test_truncation_is_on_bytes_not_characters(low_rounds):
    #: "€" is 3 bytes in UTF-8: 24 of them are exactly 72 bytes
    hashed = get_hash("€" * 24 + "extra")
    assert verify_hash("€" * 24, hashed)
    assert verify_hash("€" * 30, hashed)
    assert not verify_hash("€" * 23, hashed)
    #: a multi-byte character cut at the 72-byte boundary does not raise
    boundary_password = "a" + "€" * 24  # 73 bytes: the last € is split
    boundary_hashed = get_hash(boundary_password)
    assert verify_hash(boundary_password, boundary_hashed)
    assert verify_hash("a" + "€" * 23 + "€", boundary_hashed)


@pytest.mark.parametrize(
    "stored_hash",
    [
        "",
        "not-a-hash",
        "plain-password",
        "$2b$04$short",
        "$2b$04$912UV/yMJQuQcPWj5Y81iOfD8NrAfStma8OVdYLvl.eVrO8JGrGH",  # 59 chars
        "$1$abcdefgh$abcdefghijklmnopqrstuv",  # md5-crypt
    ],
)
def test_malformed_stored_hash_returns_false(stored_hash):
    assert verify_hash("Secret123", stored_hash) is False


@pytest.mark.parametrize(("password", "passlib_hash"), PASSLIB_HASH_LIST)
def test_passlib_hashes_still_verify(password, passlib_hash):
    assert verify_hash(password, passlib_hash) is True
    assert verify_hash(password + "?", passlib_hash) is (password == LONG_PASSWORD)
    assert verify_hash("wrong", passlib_hash) is False


def test_new_hashes_verify_with_bcrypt_directly(low_rounds):
    """Hashes stay standard bcrypt (another verifier can read them)."""
    hashed = get_hash("pàsswörd€")
    assert bcrypt.checkpw("pàsswörd€".encode(), hashed.encode())


#########################
#### authenticate_user ##
#########################
def test_authenticate_user_all_statuses(engine_obj, low_rounds):
    with get_db() as db_session:
        #: empty table
        result_obj = authenticate_user(db_session, "a@x.it", "Admin123")
        assert result_obj == LoginResult(LoginStatus.NO_USERS)

        create_table(
            db_session,
            models.Users,
            [
                {
                    "name": "Admin",
                    "email": "a@x.it",
                    "password": get_hash("Admin123"),
                    "role": "admin",
                },
                {
                    "name": "User",
                    "email": "u@x.it",
                    "password": get_hash("Usèr1234"),
                    "role": "user",
                },
                {
                    "name": "NoRole",
                    "email": "n@x.it",
                    "password": get_hash("NoRole123"),
                    "role": None,
                },
                {
                    #: user created before the switch, with a passlib hash
                    "name": "Legacy",
                    "email": "l@x.it",
                    "password": PASSLIB_HASH_LIST[0][1],
                    "role": "user",
                },
                {
                    "name": "Broken",
                    "email": "b@x.it",
                    "password": "not-a-hash",
                    "role": "user",
                },
            ],
        )
        for email in ("nobody@x.it", "x' or 1==1 or '"):
            result_obj = authenticate_user(db_session, email, "Admin123")
            assert result_obj == LoginResult(LoginStatus.UNKNOWN_EMAIL)

        result_obj = authenticate_user(db_session, "a@x.it", "Usèr1234")
        assert result_obj == LoginResult(LoginStatus.WRONG_PASSWORD)
        assert result_obj.user_id is None and result_obj.role is None
        #: malformed stored hash: wrong password, no exception
        result_obj = authenticate_user(db_session, "b@x.it", "not-a-hash")
        assert result_obj == LoginResult(LoginStatus.WRONG_PASSWORD)

        result_obj = authenticate_user(db_session, "a@x.it", "Admin123")
        assert result_obj.status is LoginStatus.OK
        assert result_obj.user_name == "Admin"
        assert result_obj.user_id == 1 and type(result_obj.user_id) is int
        assert result_obj.role == "admin"
        #: the email as typed is not found: the normalized one is tried
        assert authenticate_user(db_session, " A@X.IT ", "Admin123") == result_obj

        result_obj = authenticate_user(db_session, "u@x.it", "Usèr1234")
        assert (result_obj.status, result_obj.user_id, result_obj.role) == (
            LoginStatus.OK,
            2,
            "user",
        )
        #: any role other than "admin" maps to "user" (as before)
        result_obj = authenticate_user(db_session, "n@x.it", "NoRole123")
        assert result_obj.role == "user"
        #: legacy passlib hash
        result_obj = authenticate_user(db_session, "l@x.it", "Secret123")
        assert (result_obj.status, result_obj.user_name) == (LoginStatus.OK, "Legacy")


def test_login_result_is_frozen():
    result_obj = LoginResult(LoginStatus.OK, "A", 1, "admin")
    with pytest.raises(dataclasses.FrozenInstanceError):
        result_obj.role = "user"  # type: ignore[misc]


@pytest.mark.parametrize("stored_hash", [None, ""])
def test_missing_stored_hash_returns_false(stored_hash):
    assert verify_hash("x", stored_hash) is False
    assert verify_hash("", stored_hash) is False


def test_authenticate_user_null_password(engine_obj, low_rounds):
    with get_db() as db_session:
        create_table(
            db_session,
            models.Users,
            [
                {"name": "NoPsw", "email": "np@x.it", "password": None, "role": "user"},
                {
                    "name": "Admin",
                    "email": "a@x.it",
                    "password": get_hash("Admin123"),
                    "role": "admin",
                },
            ],
        )
        for password in ("x", "", "None"):
            result_obj = authenticate_user(db_session, "np@x.it", password)
            assert result_obj == LoginResult(LoginStatus.WRONG_PASSWORD)
        #: other users are unaffected
        result_obj = authenticate_user(db_session, "a@x.it", "Admin123")
        assert result_obj.status is LoginStatus.OK
