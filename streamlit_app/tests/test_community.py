from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from services import community
from services.settings import ServiceError


class Halt(Exception):
    pass


@pytest.fixture
def hosted(monkeypatch):
    st = Mock()
    st.secrets = {
        "ops_community": {"allowed_emails": ["Operator@example.test"]},
        "ops_gcp_service_account": {"type": "service_account", "token_uri": "https://oauth2.googleapis.com/token"},
        "auth": {"client_id": "test-placeholder"},
    }
    st.session_state = {}
    st.stop.side_effect = Halt
    st.button.return_value = False
    st.sidebar.button.return_value = False
    loader = Mock()
    monkeypatch.setattr(community, "st", st)
    monkeypatch.setattr(community, "Credentials", loader)
    return st, loader


def test_live_cloud_requires_all_settings(hosted, monkeypatch):
    st, loader = hosted
    st.secrets = {}
    monkeypatch.setenv("OPS_HOST", "community")
    with pytest.raises(ServiceError, match="requires an approved service identity"):
        community.configure_community_login()
    loader.from_service_account_info.assert_not_called()


@pytest.mark.parametrize(("logged_in", "email", "verified"), [
    (False, "", False), (True, "other@example.test", True), (True, "operator@example.test", False),
])
def test_live_cloud_rejects_unauthorized_viewers(hosted, logged_in, email, verified):
    st, loader = hosted
    claims = {"email": email, "email_verified": verified}
    st.user = SimpleNamespace(is_logged_in=logged_in, get=claims.get)
    with pytest.raises(Halt):
        community.configure_community_login()
    loader.from_service_account_info.assert_not_called()
    assert not st.session_state


def test_live_cloud_loads_identity_after_verified_login(hosted):
    st, loader = hosted
    claims = {"email": "operator@example.test", "email_verified": True}
    st.user = SimpleNamespace(is_logged_in=True, get=claims.get)
    community.configure_community_login()
    assert st.session_state["ops_gcp_identity"] is loader.from_service_account_info.return_value
