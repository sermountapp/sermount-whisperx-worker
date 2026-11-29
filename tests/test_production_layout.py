"""production/transcribe ships two NEW images (Parakeet, decoder) and must never change what
main builds: main is the live aligner, and RunPod rebuilds it on every push. The four files the
live image is built from are pinned here to their git blob hashes on main @ 94dadbc, so an edit
to any of them on this branch fails the suite (two-pass brief, Part W).

To change the live aligner, change it on main, then re-pin here on purpose."""
import hashlib
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# git rev-parse origin/main:<file> at 94dadbc (2026-11-29).
LIVE_FILES = {
    "Dockerfile": "f0ece1e902cc65db43d16c8b166c06d349b8983f",  # pragma: allowlist secret (git blob id)
    "handler.py": "f539c1f55e8e441b71dedf24e15fd6248f3ab9db",  # pragma: allowlist secret (git blob id)
    "requirements.txt": "77c529b5c49123c5e880ae377c644158f916ff94",  # pragma: allowlist secret (git blob id)
    "download_models.py": "1fb1b9dc1e4d8b99508a73be157b68be24000c9d",  # pragma: allowlist secret (git blob id)
}


def git_blob_id(path):
    with open(path, "rb") as fh:
        data = fh.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def test_the_live_aligner_files_are_byte_identical_to_main():
    changed = {name: git_blob_id(os.path.join(ROOT, name)) for name in LIVE_FILES
               if git_blob_id(os.path.join(ROOT, name)) != LIVE_FILES[name]}
    assert changed == {}, f"live aligner files changed on the production branch: {sorted(changed)}"


def test_the_blob_id_matches_git(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"hello\n")
    assert git_blob_id(str(p)) == "ce013625030ba8dba906f756967f9e9ca394464a"  # pragma: allowlist secret (git hash-object of "hello\n")
