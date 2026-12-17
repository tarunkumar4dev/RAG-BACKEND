"""Verify JWKS key-rotation handling in agent.jwt_auth without live network."""
from __future__ import annotations

import time
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from agent import jwt_auth


def _rs256_token(priv_key, kid: str, iss: str = "https://example.supabase.co/auth/v1", sub: str = "11111111-1111-1111-1111-111111111111") -> str:
    now = int(time.time())
    return jwt.encode(
        {"sub": sub, "aud": "authenticated", "role": "authenticated", "iss": iss, "iat": now, "exp": now + 300},
        priv_key,
        algorithm="RS256",
        headers={"kid": kid},
    )


def test_verify_supabase_jwt_refreshes_jwks_once_on_unknown_kid(monkeypatch):
    old_k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    new_k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    tok = _rs256_token(new_k, kid="kid-new")

    calls = []

    class FakeClient:
        def __init__(self, key_map):
            self.key_map = key_map

        def get_signing_key_from_jwt(self, token):
            kid = jwt.get_unverified_header(token).get("kid")
            calls.append((kid, list(self.key_map)))
            if kid not in self.key_map:
                raise jwt.PyJWKClientError(f'Unable to find a signing key that matches: "{kid}"')
            return SimpleNamespace(key=self.key_map[kid])

    clients = [FakeClient({"kid-old": old_k.public_key()}), FakeClient({"kid-new": new_k.public_key()})]
    idx = {"n": 0}

    def fake_jwks_client(iss: str, force_refresh: bool = False):
        if force_refresh:
            idx["n"] = 1
        return clients[idx["n"]]

    monkeypatch.setattr(jwt_auth, "_jwks_client", fake_jwks_client)
    claims = jwt_auth.verify_supabase_jwt(tok, env={"SUPABASE_URL": "https://example.supabase.co"})
    assert claims["sub"] == "11111111-1111-1111-1111-111111111111"
    assert len(calls) == 2

    # Unrecognized kid even after one force_refresh fails fast instead of looping
    bad_tok = _rs256_token(new_k, kid="kid-missing")
    with pytest.raises(jwt_auth.AuthError):
        jwt_auth.verify_supabase_jwt(bad_tok, env={"SUPABASE_URL": "https://example.supabase.co"})
