import httpx

from app.core.logging import get_logger

logger = get_logger(__name__)

MAX_TEXT_LENGTH = 4000  # WhatsApp's limit is 4096 characters
MAX_MEDIA_BYTES = 16 * 1024 * 1024  # WhatsApp's limit for audio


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
        self._api = f"{graph_url}/{api_version}"
        self._url = f"{self._api}/{phone_number_id}/messages"
        self._media_url = f"{self._api}/{phone_number_id}/media"
        self._headers = {"Authorization": f"Bearer {access_token}"}

    async def send_text(self, to: str, text: str) -> bool:
        return await self._post(
            {"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": text[:MAX_TEXT_LENGTH]}}
        )

    async def send_voice_note(self, to: str, media_id: str) -> bool:
        """Sends uploaded OGG/Opus audio as a voice note (without `voice: true` it shows as an audio file)."""
        return await self._post(
            {"messaging_product": "whatsapp", "to": to, "type": "audio", "audio": {"id": media_id, "voice": True}}
        )

    async def mark_as_read(self, message_id: str) -> bool:
        return await self._post({"messaging_product": "whatsapp", "status": "read", "message_id": message_id})

    async def download_media(self, media_id: str) -> bytes | None:
        """Downloads a customer's file (e.g. a voice note). Meta first gives a short-lived URL, then the file."""
        info = await self._request("GET", f"{self._api}/{media_id}")
        url = info.json().get("url") if info else None
        if not url:
            return None
        file = await self._request("GET", url, timeout=60)
        if file is None:
            return None
        if len(file.content) > MAX_MEDIA_BYTES:
            logger.error("WhatsApp media too large", extra={"bytes": len(file.content)})
            return None
        return file.content

    async def upload_media(self, content: bytes, mime_type: str, filename: str) -> str | None:
        """Uploads a file to send later. Returns its media id."""
        response = await self._request(
            "POST",
            self._media_url,
            data={"messaging_product": "whatsapp", "type": mime_type},
            files={"file": (filename, content, mime_type)},
            timeout=60,
        )
        return response.json().get("id") if response else None

    async def _post(self, payload: dict) -> bool:
        return await self._request("POST", self._url, json=payload) is not None

    async def _request(self, method: str, url: str, *, timeout: float = 15, **kwargs) -> httpx.Response | None:
        try:
            response = await self._http.request(method, url, headers=self._headers, timeout=timeout, **kwargs)
        except httpx.HTTPError as exc:
            logger.error("WhatsApp API unreachable", extra={"error": repr(exc)})
            return None
        if response.status_code >= 400:
            logger.error("WhatsApp API error", extra={"status": response.status_code, "body": response.text[:500]})
            return None
        return response
