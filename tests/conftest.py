import pytest

from app import auth, tracing


@pytest.fixture(autouse=True)
def traces_go_to_a_temp_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(tracing, "TRACE_DIR", str(tmp_path / "traces"))


@pytest.fixture(autouse=True)
def cheap_password_hashes(monkeypatch):
    monkeypatch.setattr(auth, "SCRYPT_N", 2**4)
