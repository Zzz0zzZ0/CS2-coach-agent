"""Conservative separation of the current Demo from retrieved match evidence."""
import hashlib
import re

from app.services.round_windows import PARSER_VERSION

SOURCE_FIELDS = ("demo_sha256", "parser_version", "dataset_version")


def indexed_demos(paths):
    """Fingerprint the input batch once and avoid indexing renamed copies twice."""
    unique = {}
    for path in paths:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        unique.setdefault(digest, path)
    batch = hashlib.sha256((PARSER_VERSION + "".join(sorted(unique))).encode()).hexdigest()
    for digest, path in unique.items():
        yield path, digest, batch


def series_key(value):
    value = str(value or "").strip().casefold()
    # Uploaded filenames may have a random prefix. Keep the competition ID
    # across map numbers and renamed exports with the same match ID.
    ids = re.findall(r"(?:^|[-_])(\d{7})(?=[-_.]|$)", value)
    return ids[-1] if ids else value


def current_identity(match):
    extra = match.get("extra_data") or {}
    digest = extra.get("demo_sha256") or match.get("demo_sha256")
    return series_key(match.get("match_id")), str(digest or "").lower()


def independent(metadata, identity):
    match_id, digest = identity
    if not match_id and not digest:
        # Standalone search does not have a current match.
        return True
    if metadata.get("context_level") == "community_summary":
        members = metadata.get("member_matches") or []
        hashes = metadata.get("member_hashes") or []
        if not members or not all(members):
            return False
    else:
        members = [metadata.get("match_id")]
        hashes = [metadata.get("demo_sha256")]
    if match_id and match_id in {series_key(member) for member in members}:
        return False
    if digest:
        # Legacy index entries cannot prove independence from a renamed upload.
        if not hashes or not all(re.fullmatch(r"[a-fA-F0-9]{64}", h or "") for h in hashes):
            return False
        return digest not in {h.lower() for h in hashes}
    return all(members)
