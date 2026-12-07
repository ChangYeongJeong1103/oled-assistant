"""The OpenAI client uses workload identity only when both IDs are set, and an API key otherwise."""
import openai_auth


def record_client(monkeypatch):
    """Replace `OpenAI` with a recorder so no real client or network call is made."""
    calls = []
    monkeypatch.setattr(openai_auth, "OpenAI", lambda **kwargs: calls.append(kwargs))
    return calls


def test_api_key_mode_without_wif_ids(monkeypatch):
    monkeypatch.delenv(openai_auth.IDP_ENV, raising=False)
    monkeypatch.setenv(openai_auth.SA_ENV, "user-123")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    calls = record_client(monkeypatch)
    openai_auth.make_openai_client(timeout=5)
    assert calls == [{"timeout": 5}]
    assert openai_auth.credentials_available()


def test_wif_mode_ignores_api_key(monkeypatch):
    monkeypatch.setenv(openai_auth.IDP_ENV, " idp_abc ")
    monkeypatch.setenv(openai_auth.SA_ENV, "user-123")
    monkeypatch.setenv("OPENAI_API_KEY", "leftover-key")
    calls = record_client(monkeypatch)
    openai_auth.make_openai_client(max_retries=0)
    identity = calls[0]["workload_identity"]
    assert identity["identity_provider_id"] == "idp_abc"
    assert identity["service_account_id"] == "user-123"
    assert "api_key" not in calls[0]


def test_no_credentials(monkeypatch):
    for name in (openai_auth.IDP_ENV, openai_auth.SA_ENV, "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert not openai_auth.credentials_available()
