import json

import pytest

from bench.sweep import CachingClient, checkpointed_sweep


def test_checkpointed_sweep_writes_all_rows(tmp_path):
    out = tmp_path / "rows.jsonl"
    calls = []

    def eval_fn(item):
        calls.append(item)
        return {"value": item * 2}

    rows = checkpointed_sweep([1, 2, 3], str, eval_fn, out, {"k": 1})
    assert [r["value"] for r in rows] == [2, 4, 6]
    assert calls == [1, 2, 3]


def test_checkpointed_sweep_resumes_and_skips_done_items(tmp_path):
    out = tmp_path / "rows.jsonl"
    calls = []

    def eval_fn(item):
        calls.append(item)
        return {"value": item * 2}

    checkpointed_sweep([1, 2], str, eval_fn, out, {"k": 1})
    calls.clear()
    rows = checkpointed_sweep([1, 2, 3], str, eval_fn, out, {"k": 1})
    assert calls == [3]  # 1, 2 already done -> skipped
    assert [r["value"] for r in rows] == [2, 4, 6]


def test_checkpointed_sweep_tolerates_partial_final_line(tmp_path):
    out = tmp_path / "rows.jsonl"
    out.write_text(
        json.dumps({"_config": {"k": 1}}) + "\n"
        + json.dumps({"_key": "1", "value": 2}) + "\n"
        + '{"_key": "2", "val'  # simulated mid-write crash
    )
    calls = []

    def eval_fn(item):
        calls.append(item)
        return {"value": item * 2}

    rows = checkpointed_sweep([1, 2], str, eval_fn, out, {"k": 1})
    assert calls == [2]  # item 1 was already complete; item 2's partial line was dropped and re-run
    assert sorted(r["value"] for r in rows) == [2, 4]


def test_checkpointed_sweep_raises_on_config_mismatch(tmp_path):
    out = tmp_path / "rows.jsonl"
    checkpointed_sweep([1], str, lambda i: {"value": i}, out, {"seeds": 5})
    with pytest.raises(ValueError, match="config mismatch"):
        checkpointed_sweep([1], str, lambda i: {"value": i}, out, {"seeds": 3})


class _FakeResponse:
    def __init__(self, status_code, text):
        self.status_code = status_code
        self.text = text

    def json(self):
        return json.loads(self.text)


class _FakeClient:
    def __init__(self, responses):
        self._responses = responses
        self.n_calls = 0

    def get(self, url, params=None, headers=None):
        self.n_calls += 1
        return self._responses.pop(0)


def test_caching_client_caches_200_and_skips_second_network_call(tmp_path):
    fake = _FakeClient([_FakeResponse(200, '{"a": 1}')])
    cache = CachingClient(fake, tmp_path / "cache")
    r1 = cache.get("http://x", params={"q": "a"})
    r2 = cache.get("http://x", params={"q": "a"})
    assert r1.json() == r2.json() == {"a": 1}
    assert fake.n_calls == 1  # second .get served from disk cache


def test_caching_client_does_not_cache_throttled_response(tmp_path):
    fake = _FakeClient([_FakeResponse(429, ""), _FakeResponse(200, '{"a": 1}')])
    cache = CachingClient(fake, tmp_path / "cache")
    r1 = cache.get("http://x", params={"q": "a"})
    r2 = cache.get("http://x", params={"q": "a"})
    assert r1.status_code == 429
    assert r2.json() == {"a": 1}
    assert fake.n_calls == 2  # 429 wasn't cached, so both calls hit "network"
