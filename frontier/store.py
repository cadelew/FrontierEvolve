"""Content-addressed artifact store.

Every artifact the system produces or consumes — candidate source, patches,
stdout/stderr, LLM prompts and responses — is stored here, keyed by the
sha256 of its (uncompressed) bytes. Content addressing gives automatic
dedup for free: an LLM regenerating an identical patch, or two evaluations
producing byte-identical stdout, cost one write, not two.

Blobs are zstd-compressed on disk and written atomically (temp file + link,
then unlink the temp) so a crash mid-write can never leave a corrupt or
partial blob visible under its final hash.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import tempfile

import zstandard

_ZSTD_LEVEL = 9


def content_hash(data: bytes) -> str:
    """The address of `data`: sha256 hex digest, prefixed for future-proofing
    against a hash-algorithm change (`sha256:<hex>` rather than a bare hex
    string that would silently ambiguate on a future format)."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


class ContentStore:
    """A local-disk, sha256-addressed, zstd-compressed blob store.

    Not a cache with eviction — callers that want garbage collection (e.g.
    dropping non-elite lineages after N generations, per the plan's storage
    edge cases) do so explicitly via `delete`; nothing here evicts on its
    own.
    """

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cctx = zstandard.ZstdCompressor(level=_ZSTD_LEVEL)
        self._dctx = zstandard.ZstdDecompressor()

    def _path_for(self, digest: str) -> pathlib.Path:
        if not digest.startswith("sha256:") or len(digest) != len("sha256:") + 64:
            raise ValueError(f"not a valid content hash: {digest!r}")
        hex_part = digest[len("sha256:") :]
        # Two-level sharding (256 * 256 buckets) keeps any single directory
        # small even at millions of artifacts.
        shard_a, shard_b = hex_part[:2], hex_part[2:4]
        return self.root / shard_a / shard_b / f"{hex_part}.zst"

    def put(self, data: bytes) -> str:
        """Store `data`, returning its content hash. Idempotent: writing the
        same bytes twice is a no-op the second time."""
        digest = content_hash(data)
        path = self._path_for(digest)
        if path.exists():
            return digest

        path.parent.mkdir(parents=True, exist_ok=True)
        compressed = self._cctx.compress(data)

        # Atomic write: write to a temp file in the same directory (so the
        # rename is same-filesystem and therefore atomic on POSIX), then
        # rename into place. A concurrent writer racing on the same digest
        # is fine — same content, same target path, last rename wins and
        # both writers observe success.
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(compressed)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass
            raise

        return digest

    def get(self, digest: str) -> bytes:
        path = self._path_for(digest)
        try:
            compressed = path.read_bytes()
        except FileNotFoundError:
            raise KeyError(f"no artifact with hash {digest!r}") from None
        return self._dctx.decompress(compressed)

    def exists(self, digest: str) -> bool:
        return self._path_for(digest).exists()

    def delete(self, digest: str) -> None:
        """Best-effort delete; missing blob is not an error (already GC'd,
        or never existed under a hash the caller merely guessed)."""
        try:
            self._path_for(digest).unlink()
        except FileNotFoundError:
            pass

    def put_text(self, text: str) -> str:
        return self.put(text.encode("utf-8"))

    def get_text(self, digest: str) -> str:
        return self.get(digest).decode("utf-8")
