import hashlib

from atlas.kernel.provenance import make_provenance


def test_make_provenance_hashes_prompt_and_inputs():
    prov = make_provenance("deepseek-chat", prompt="hello", inputs="world")
    assert prov.prompt_hash == hashlib.sha256(b"hello").hexdigest()
    assert prov.inputs_hash == hashlib.sha256(b"world").hexdigest()


def test_make_provenance_none_when_no_prompt_or_inputs():
    prov = make_provenance("system")
    assert prov.prompt_hash is None
    assert prov.inputs_hash is None


def test_make_provenance_never_stores_verbatim_text():
    prov = make_provenance("deepseek-chat", prompt="a secret prompt")
    assert "secret" not in prov.prompt_hash


def test_make_provenance_carries_created_by_and_parent():
    prov = make_provenance("human", parent_event_id="evt_abc123")
    assert prov.created_by == "human"
    assert prov.parent_event_id == "evt_abc123"


def test_make_provenance_git_sha_resolves_to_nonempty_string():
    prov = make_provenance("system")
    assert isinstance(prov.git_sha, str)
    assert len(prov.git_sha) > 0
