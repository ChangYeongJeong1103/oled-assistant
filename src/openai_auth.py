"""OpenAI client factory: Workload Identity Federation on Cloud Run, API key locally.

On Cloud Run the SDK exchanges the service's Google ID token for a short-lived OpenAI token, so no long-lived key is stored anywhere.
WIF turns on only when both `OPENAI_IDENTITY_PROVIDER_ID` and `OPENAI_SERVICE_ACCOUNT_ID` are set; otherwise the SDK reads `OPENAI_API_KEY` as before.
The SDK rejects `api_key` and `workload_identity` together, so exactly one is passed.
Requires openai>=3.65.0.
"""
import os

from openai import OpenAI

IDP_ENV = "OPENAI_IDENTITY_PROVIDER_ID"
SA_ENV = "OPENAI_SERVICE_ACCOUNT_ID"


def wif_enabled():
    """Return True when both WIF environment variables are set."""
    return bool(os.getenv(IDP_ENV, "").strip()) and bool(os.getenv(SA_ENV, "").strip())


def credentials_available():
    """Return True when the app can authenticate to OpenAI with WIF or an API key."""
    return wif_enabled() or bool(os.getenv("OPENAI_API_KEY"))


def make_openai_client(**kwargs):
    """Build an `OpenAI` client; `kwargs` such as `timeout` and `max_retries` are passed through."""
    if wif_enabled():
        from openai.auth import gcp_id_token_provider

        return OpenAI(
            workload_identity={
                "identity_provider_id": os.environ[IDP_ENV].strip(),
                "service_account_id": os.environ[SA_ENV].strip(),
                # Reads the Google ID token from the Cloud Run metadata server.
                "provider": gcp_id_token_provider(),
            },
            **kwargs,
        )
    return OpenAI(**kwargs)
