from hashlib import sha256

from darkforest_one.governance.manifest import digest_file


def test_digest_file_records_content_and_size(tmp_path) -> None:
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("darkforest-one\n", encoding="utf-8")
    digest = digest_file(artifact)
    assert digest.size_bytes == len(b"darkforest-one\n")
    assert digest.sha256 == sha256(b"darkforest-one\n").hexdigest()
