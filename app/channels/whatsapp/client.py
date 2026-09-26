"""Thin async client for the WhatsApp Business Cloud API (Meta Graph API)."""

import httpx

from app.core.logging import get_logger

logger = get_logger(__name__)

MAX_TEXT_LENGTH = 4000  # WhatsApp's limit is 4096 characters


class WhatsAppClient:
    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        access_token: str,
        phone_number_id: str,
        api_version: str,
        graph_url: str,
    ) -> None:
        self._http = http
        self._url = f"{graph_url}/{api_version}/{phone_number_id}/messages"
        self._headers = {"Authorization": f"Bearer {access_token}"}

    async def send_text(self, to: str, text: str) -> bool:
        return await self._post(
            {"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": text[:MAX_TEXT_LENGTH]}}
        )

    async def mark_as_read(self, message_id: str) -> bool:
        return await self._post({"messaging_product": "whatsapp", "status": "read", "message_id": message_id})

    async def _post(self, payload: dict) -> bool:
        try:
            response = await self._http.post(self._url, json=payload, headers=self._headers, timeout=15)
        except httpx.HTTPError as exc:
            logger.error("WhatsApp API unreachable", extra={"error": repr(exc)})
            return False
        if response.status_code >= 400:
            logger.error("WhatsApp API error", extra={"status": response.status_code, "body": response.text[:500]})
            return False
        return True
