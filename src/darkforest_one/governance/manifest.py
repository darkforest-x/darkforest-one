from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from string import hexdigits


@dataclass(frozen=True, slots=True)
class ArtifactDigest:
    path: str
    sha256: str
    size_bytes: int


def digest_file(path: str | Path) -> ArtifactDigest:
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"artifact does not exist: {artifact_path}")

    digest = sha256()
    size = 0
    with artifact_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return ArtifactDigest(path=str(artifact_path), sha256=digest.hexdigest(), size_bytes=size)


@dataclass(frozen=True, slots=True)
class RunManifest:
    protocol_version: str
    config_sha256: str
    source_commit: str
    created_at: datetime

    def validate(self) -> None:
        if not all((self.protocol_version, self.config_sha256, self.source_commit)):
            raise ValueError("manifest identifiers cannot be empty")
        if len(self.config_sha256) != 64 or any(
            character not in hexdigits for character in self.config_sha256
        ):
            raise ValueError("config_sha256 must be a SHA-256 hex digest")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() != timedelta(0):
            raise ValueError("created_at must be timezone-aware UTC")
