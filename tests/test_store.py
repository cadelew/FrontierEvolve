from frontier.store import ContentStore, content_hash


def test_put_get_roundtrip(tmp_path):
    store = ContentStore(tmp_path / "cas")
    digest = store.put(b"hello world")
    assert digest == content_hash(b"hello world")
    assert store.get(digest) == b"hello world"


def test_dedup_is_idempotent(tmp_path):
    store = ContentStore(tmp_path / "cas")
    d1 = store.put(b"same content")
    d2 = store.put(b"same content")
    assert d1 == d2

    # only one shard directory entry should exist for this content
    matches = list((tmp_path / "cas").rglob("*.zst"))
    assert len(matches) == 1


def test_different_content_different_hash(tmp_path):
    store = ContentStore(tmp_path / "cas")
    d1 = store.put(b"a")
    d2 = store.put(b"b")
    assert d1 != d2


def test_missing_key_raises(tmp_path):
    store = ContentStore(tmp_path / "cas")
    fake = content_hash(b"never written")
    assert not store.exists(fake)
    try:
        store.get(fake)
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError")


def test_text_roundtrip(tmp_path):
    store = ContentStore(tmp_path / "cas")
    digest = store.put_text("héllo — unicode")
    assert store.get_text(digest) == "héllo — unicode"


def test_delete_is_idempotent(tmp_path):
    store = ContentStore(tmp_path / "cas")
    digest = store.put(b"to be deleted")
    store.delete(digest)
    assert not store.exists(digest)
    store.delete(digest)  # second delete must not raise


def test_invalid_hash_rejected(tmp_path):
    store = ContentStore(tmp_path / "cas")
    try:
        store.get("not-a-real-hash")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_large_blob_and_compression_effective(tmp_path):
    store = ContentStore(tmp_path / "cas")
    data = b"x" * 10_000_000  # highly compressible
    digest = store.put(data)
    assert store.get(digest) == data
    on_disk = store._path_for(digest).stat().st_size
    assert on_disk < len(data) // 100
