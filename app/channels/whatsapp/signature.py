"""
Verifies that a webhook request really comes from Meta.
Meta signs the raw body with your App Secret (HMAC-SHA256) and sends it
in the "X-Hub-Signature-256" header.
"""

import hashlib
import hmac


def sign(body: bytes, app_secret: str) -> str:
    return "sha256=" + hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()


def verify_signature(body: bytes, signature_header: str | None, app_secret: str) -> bool:
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    return hmac.compare_digest(sign(body, app_secret), signature_header)
