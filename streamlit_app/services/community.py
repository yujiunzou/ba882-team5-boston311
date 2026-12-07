import os

import streamlit as st
from google.oauth2.service_account import Credentials
from google.auth.exceptions import GoogleAuthError

from services.settings import ServiceError


def configure_community_login():
    """Gate Community Cloud live access before constructing any GCP clients."""
    try:
        hosted = st.secrets.get("ops_community")
        credential_info = st.secrets.get("ops_gcp_service_account")
        auth = st.secrets.get("auth")
    except FileNotFoundError:
        hosted = credential_info = auth = None
    if hosted is None and credential_info is None and os.getenv("OPS_HOST") != "community":
        return

    allowlist = hosted.get("allowed_emails", []) if hosted else []
    if (not credential_info or not auth or not isinstance(allowlist, list)
            or not allowlist or any(not isinstance(email, str) or not email.strip() for email in allowlist)):
        raise ServiceError("Community Cloud live mode requires OIDC, an email allowlist and an approved service identity.")
    if not st.user.is_logged_in:
        st.info("Sign in with an authorized Google account for live data.")
        if st.button("Sign in with Google", type="primary"):
            try:
                st.login()
            except Exception:
                st.error("Google sign-in is unavailable. Check the configured OAuth settings.")
        st.stop()

    allowed = {email.strip().casefold() for email in allowlist}
    if st.user.get("email_verified") is not True or str(st.user.get("email", "")).casefold() not in allowed:
        st.error("This Google account is not authorized for live data.")
        if st.button("Sign out"):
            st.logout()
        st.stop()
    if st.sidebar.button("Sign out"):
        st.logout()

    fields = dict(credential_info)
    if (fields.get("type") != "service_account"
            or fields.get("token_uri") != "https://oauth2.googleapis.com/token"):
        raise ServiceError("Invalid Google service identity configuration.")
    try:
        st.session_state["ops_gcp_identity"] = Credentials.from_service_account_info(
            fields, scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
    except (GoogleAuthError, ValueError, TypeError) as exc:
        raise ServiceError("Unable to load the approved Google service identity.") from exc
