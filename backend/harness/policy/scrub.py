import re

REDACTED = "[REDACTED]"

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
)

_TOKEN_PREFIX_RE = re.compile(
    r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{12,}|gsk_[A-Za-z0-9_-]{12,}|nvapi-[A-Za-z0-9_-]{12,}"
    r"|AIza[0-9A-Za-z_-]{16,}|gh[po]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,})\b"
)

_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(Bearer|Basic)\s+([A-Za-z0-9._~+/=-]{8,})"
)

_ENV_SECRET_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET_KEY|ACCESS_KEY|PRIVATE_KEY|SECRET|TOKEN|PASSWORD))\b"
    r"(\s*[=:]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)


def scrub_secrets(text: str) -> str:
    """Redact common API keys, tokens, private keys, and secret assignments."""
    if not text:
        return text
    scrubbed = _PRIVATE_KEY_RE.sub(REDACTED, text)
    scrubbed = _TOKEN_PREFIX_RE.sub(REDACTED, scrubbed)
    scrubbed = _AUTH_HEADER_RE.sub(rf"\1 {REDACTED}", scrubbed)
    scrubbed = _ENV_SECRET_RE.sub(rf"\1\2{REDACTED}", scrubbed)
    return scrubbed
