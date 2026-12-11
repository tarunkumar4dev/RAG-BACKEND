"""with_retry must see through storage3's UnboundLocalError: on a dropped connection storage3 0.8.x raises
UnboundLocalError (its except block reads an unset `response`) with the real RemoteProtocolError as __context__.
7 Dec 2026 load test: 13 of 20 copies failed this way after a paid AI check, and each re-run paid again."""
import httpx
import pytest
from storage3._sync.file_api import SyncBucketActionsMixin

import app.routers.smart_assignment_router as sar


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(sar.time, "sleep", lambda s: None)


class _DroppingClient:
    """Fails the first `drops` requests like a closed HTTP/2 connection, then answers 200."""

    def __init__(self, drops):
        self.drops = drops
        self.calls = 0

    def request(self, method, url, **kw):
        self.calls += 1
        if self.calls <= self.drops:
            raise httpx.RemoteProtocolError("Server disconnected")
        return httpx.Response(200, json={"Key": "ok"}, request=httpx.Request(method, url))


class _Bucket(SyncBucketActionsMixin):
    def __init__(self, client):
        self._client = client


def test_storage3_hides_the_disconnect_behind_unbound_local_error():
    # documents the library bug this guards against; if storage3 fixes it the retry still works
    with pytest.raises(Exception) as exc:
        _Bucket(_DroppingClient(1))._request("POST", "https://x/storage/v1/object/b/p")
    assert isinstance(exc.value, UnboundLocalError) or "Server disconnected" in str(exc.value)


def test_dropped_storage_upload_is_retried():
    client = _DroppingClient(2)
    r = sar.with_retry(lambda: _Bucket(client)._request("POST", "https://x/storage/v1/object/b/p"))
    assert r.status_code == 200
    assert client.calls == 3


def test_gives_up_after_the_last_attempt():
    client = _DroppingClient(5)
    with pytest.raises(Exception):
        sar.with_retry(lambda: _Bucket(client)._request("POST", "https://x/storage/v1/object/b/p"))
    assert client.calls == 3


def test_plain_unbound_local_error_is_not_retried():
    calls = []

    def bug():
        calls.append(1)
        raise UnboundLocalError("cannot access local variable 'x'")

    with pytest.raises(UnboundLocalError):
        sar.with_retry(bug)
    assert len(calls) == 1


def test_client_errors_are_not_retried():
    calls = []

    def refused():
        calls.append(1)
        raise ValueError("400 Bad Request: invalid key")

    with pytest.raises(ValueError):
        sar.with_retry(refused)
    assert len(calls) == 1


def test_cause_chain_is_followed():
    try:
        try:
            raise ConnectionResetError("Connection reset by peer")
        except ConnectionResetError as inner:
            raise RuntimeError("upload failed") from inner
    except RuntimeError as e:
        assert sar._is_transient(e)
    assert not sar._is_transient(RuntimeError("upload failed"))
