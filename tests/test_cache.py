import concurrent.futures
from pathlib import Path

from prism.cache import JsonlStore, request_key

MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": [{"type": "text", "text": "hi"}]},
]
PARAMS = {"temperature": 0, "seed": 1}


def test_request_key_deterministic():
    a = request_key("m1", None, MESSAGES, PARAMS)
    b = request_key("m1", None, MESSAGES, PARAMS)
    assert a == b


def test_request_key_changes_with_inputs():
    base = request_key("m1", None, MESSAGES, PARAMS)
    assert request_key("m2", None, MESSAGES, PARAMS) != base
    assert request_key("m1", {"order": ["x"]}, MESSAGES, PARAMS) != base
    assert request_key("m1", None, MESSAGES, {"temperature": 1, "seed": 1}) != base


def test_request_key_redacts_image_urls():
    long_url = "data:image/jpeg;base64," + ("A" * 5000)
    messages = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": long_url}}]},
    ]
    key1 = request_key("m1", None, messages, PARAMS)
    messages2 = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": long_url + "extra"}}]},
    ]
    key2 = request_key("m1", None, messages2, PARAMS)
    assert key1 != key2


def test_jsonl_store_append_and_keys(tmp_path: Path):
    store = JsonlStore(str(tmp_path / "sub" / "store.jsonl"))
    assert store.keys() == set()
    store.append({"key": "a", "value": 1})
    store.append({"key": "b", "value": 2})
    assert store.keys() == {"a", "b"}


def test_jsonl_store_keys_can_skip_statuses(tmp_path: Path):
    store = JsonlStore(str(tmp_path / "s.jsonl"))
    store.append({"key": "a", "status": "ok"})
    store.append({"key": "b", "status": "error"})
    assert store.keys() == {"a", "b"}
    assert store.keys(skip_statuses=frozenset({"error"})) == {"a"}


def test_jsonl_store_thread_safe_append(tmp_path: Path):
    store = JsonlStore(str(tmp_path / "store.jsonl"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: store.append({"key": f"k{i}", "i": i}), range(50)))
    assert len(store.keys()) == 50
