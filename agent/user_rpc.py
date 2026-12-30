"""Database functions called AS THE SIGNED-IN USER: `${SUPABASE_URL}/rest/v1/rpc/<fn>` with the user's own Bearer token
(+ the anon key as `apikey`), so Postgres sees auth.uid() = that user and every check in the function applies exactly as
in the app. There is deliberately no service-role / agent_ro path here: this is the agent's only way to write."""
from __future__ import annotations

import json
import os
from typing import Any, Optional, Protocol

import httpx


class RpcError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code or ""
        self.message = message or ""


class UserRpc(Protocol):
    def call(self, fn: str, args: dict) -> Any: ...


class PostgrestRpc:
    def __init__(self, base_url: str, anon_key: str, jwt: str, timeout_s: float = 10.0):
        if not (base_url and anon_key and jwt):
            raise RpcError("config", "SUPABASE_URL, SUPABASE_ANON_KEY and a signed-in user are needed")
        self.base = base_url.rstrip("/") + "/rest/v1"
        self.headers = {"apikey": anon_key, "Authorization": f"Bearer {jwt}", "Content-Type": "application/json",
                        "Accept": "application/json"}
        self.timeout = timeout_s

    @classmethod
    def from_env(cls, jwt: Optional[str]) -> "PostgrestRpc":
        return cls(os.getenv("SUPABASE_URL", ""), os.getenv("SUPABASE_ANON_KEY", ""), jwt or "")

    def call(self, fn: str, args: dict) -> Any:
        try:
            r = httpx.post(f"{self.base}/rpc/{fn}", headers=self.headers, content=json.dumps(args, default=str),
                           timeout=self.timeout)
        except httpx.HTTPError as e:
            raise RpcError("network", type(e).__name__) from None
        if r.status_code >= 400:
            try:
                body = r.json()
            except ValueError:
                body = {}
            code = str(body.get("code") or "")
            if r.status_code == 401 or code.startswith("PGRST30"):
                code = "auth"
            elif r.status_code >= 500 and not code:
                code = "network"
            raise RpcError(code or str(r.status_code), str(body.get("message") or "")[:300])
        return r.json() if r.content else None
