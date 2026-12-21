import json

from app.channels.whatsapp import messages
from app.channels.whatsapp.payload import TextMessage, UnsupportedMessage, VoiceMessage, parse_incoming_messages
from app.channels.whatsapp.signature import sign, verify_signature
from app.core.errors import LLMUnavailableError
from app.voice.base import NoSpeechError


def webhook_body(*msgs: dict) -> bytes:
    return json.dumps(
        {
            "object": "whatsapp_business_account",
            "entry": [{"id": "1", "changes": [{"field": "messages", "value": {"messages": list(msgs)}}]}],
        }
    ).encode()


def text_msg(msg_id: str, text: str, sender: str = "919876543210") -> dict:
    return {"id": msg_id, "from": sender, "type": "text", "text": {"body": text}}


def voice_msg(msg_id: str, sender: str = "919876543210") -> dict:
    audio = {"id": "media.in", "mime_type": "audio/ogg; codecs=opus", "voice": True}
    return {"id": msg_id, "from": sender, "type": "audio", "audio": audio}


def post_webhook(client, body: bytes, secret: str = "app-secret"):
    return client.post(
        "/api/whatsapp/webhook",
        content=body,
        headers={"x-hub-signature-256": sign(body, secret), "content-type": "application/json"},
    )


# --- health + website chat ----------------------------------------------------------


def test_health_reports_indexed_knowledge(client):
    data = client.get("/health").json()
    assert data["status"] == "ok"
    assert data["knowledge_indexed"] is True and data["knowledge_chunks"] == 4
    assert data["whatsapp_enabled"] is True


def test_chat_answers_with_relevant_knowledge(client, fake_llm):
    res = client.post("/api/chat", json={"messages": [{"role": "user", "content": "How long is delivery?"}]})
    assert res.status_code == 200
    assert res.json() == {"reply": "Fake answer"}
    assert "3-5 working days" in fake_llm.calls[0][0].content


def test_chat_rejects_invalid_requests(client):
    res = client.post("/api/chat", json={"messages": []})
    assert res.status_code == 422
    assert res.json()["code"] == "VALIDATION_ERROR"

    res = client.post("/api/chat", json={"messages": [{"role": "assistant", "content": "hi"}]})
    assert res.status_code == 400
    assert res.json() == {"error": "Please type a question.", "code": "VALIDATION_ERROR"}


def test_chat_returns_friendly_error_when_ai_is_offline(client, fake_llm):
    fake_llm.error = LLMUnavailableError("connection refused")
    res = client.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert res.status_code == 503
    assert "offline" in res.json()["error"]


def test_chat_is_rate_limited_per_visitor(client):
    body = {"messages": [{"role": "user", "content": "hi"}]}
    codes = [client.post("/api/chat", json=body).status_code for _ in range(6)]
    assert codes == [200] * 5 + [429]


def test_cors_allows_only_configured_origins(client):
    headers = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    ok = client.options("/api/chat", headers={**headers, "Origin": "https://paperhue.com"})
    bad = client.options("/api/chat", headers={**headers, "Origin": "https://evil.example"})
    assert ok.headers.get("access-control-allow-origin") == "https://paperhue.com"
    assert "access-control-allow-origin" not in bad.headers


# --- WhatsApp: pure functions ----------------------------------------------------------


def test_signature_verification():
    body = b'{"a":1}'
    assert verify_signature(body, sign(body, "s"), "s")
    assert not verify_signature(body, sign(body, "other"), "s")
    assert not verify_signature(body + b" ", sign(body, "s"), "s")
    assert not verify_signature(body, None, "s")


def test_payload_parsing():
    payload = json.loads(
        webhook_body(
            text_msg("m1", " hi "),
            {"id": "m2", "from": "91", "type": "audio", "audio": {"id": "x"}},
            {"id": "m3", "from": "91", "type": "image", "image": {"id": "y"}},
        )
    )
    assert parse_incoming_messages(payload) == [
        TextMessage(id="m1", sender="919876543210", text="hi"),
        VoiceMessage(id="m2", sender="91", media_id="x"),
        UnsupportedMessage(id="m3", sender="91", type="image"),
    ]
    status_update = {"entry": [{"changes": [{"value": {"statuses": [{"id": "x"}]}}]}]}
    assert parse_incoming_messages(status_update) == []
    assert parse_incoming_messages("garbage") == []


# --- WhatsApp: webhook endpoints --------------------------------------------------------


def test_webhook_verification(client):
    params = {"hub.mode": "subscribe", "hub.verify_token": "verify-me", "hub.challenge": "12345"}
    assert client.get("/api/whatsapp/webhook", params=params).text == "12345"
    bad = client.get("/api/whatsapp/webhook", params={**params, "hub.verify_token": "wrong"})
    assert bad.status_code == 403


def test_webhook_rejects_bad_signature(client, whatsapp_api):
    res = post_webhook(client, webhook_body(text_msg("m1", "hi")), secret="wrong-secret")
    assert res.status_code == 401
    assert whatsapp_api.calls == []


def test_webhook_answers_customer_and_remembers_conversation(client, fake_llm, whatsapp_api):
    assert post_webhook(client, webhook_body(text_msg("m1", "Do you ship to Delhi?"))).status_code == 200
    assert post_webhook(client, webhook_body(text_msg("m2", "And refunds?"))).status_code == 200

    assert whatsapp_api.texts == [("919876543210", "Fake answer"), ("919876543210", "Fake answer")]
    assert whatsapp_api.calls[0]["status"] == "read"  # marked as read first
    assert whatsapp_api.calls[0]["auth"] == "Bearer test-token"
    assert whatsapp_api.calls[0]["url"] == "https://graph.facebook.com/v23.0/12345/messages"
    # second question includes the first exchange as context
    assert [m.role for m in fake_llm.calls[1]] == ["system", "user", "assistant", "user"]


def test_webhook_ignores_duplicate_deliveries(client, fake_llm):
    body = webhook_body(text_msg("dup", "hi"))
    post_webhook(client, body)
    post_webhook(client, body)
    assert len(fake_llm.calls) == 1


def test_webhook_replies_politely_to_voice_notes_when_voice_is_off(client, fake_llm, whatsapp_api):
    post_webhook(client, webhook_body(voice_msg("v1")))
    assert whatsapp_api.texts == [("919876543210", messages.UNSUPPORTED_TYPE)]
    assert whatsapp_api.downloads == []
    assert fake_llm.calls == []


def test_webhook_sends_error_message_and_forgets_question_when_ai_is_offline(client, fake_llm, whatsapp_api):
    fake_llm.error = LLMUnavailableError("down")
    post_webhook(client, webhook_body(text_msg("m1", "hi")))
    assert "offline" in whatsapp_api.texts[0][1]

    fake_llm.error = None
    post_webhook(client, webhook_body(text_msg("m2", "hello again")))
    # the failed question was not kept in memory
    assert [m.role for m in fake_llm.calls[-1]] == ["system", "user"]


# --- WhatsApp: voice notes ----------------------------------------------------------------


def test_health_reports_voice(client, voice_client):
    assert client.get("/health").json()["whatsapp_voice_enabled"] is False
    assert voice_client.get("/health").json()["whatsapp_voice_enabled"] is True


def test_voice_note_is_answered_with_a_voice_note(voice_client, fake_llm, fake_stt, fake_tts, whatsapp_api):
    assert post_webhook(voice_client, webhook_body(voice_msg("v1"))).status_code == 200

    # downloaded with the token: media info first, then the file itself
    assert whatsapp_api.downloads == ["https://graph.facebook.com/v23.0/media.in", whatsapp_api.MEDIA_URL]
    assert fake_stt.received == [b"OggS-voice-note"]
    # the transcript is the question
    assert fake_llm.calls[0][-1].content == "How long is delivery?"
    assert "3-5 working days" in fake_llm.calls[0][0].content
    # the reply is spoken, uploaded as OGG and sent as a voice note, without extra text
    assert fake_tts.spoken == ["Fake answer"]
    assert b"OggS-reply" in whatsapp_api.uploads[0] and b"audio/ogg" in whatsapp_api.uploads[0]
    assert whatsapp_api.audios == [("919876543210", "media.out")]
    assert whatsapp_api.texts == []


def test_voice_and_text_share_one_conversation(voice_client, fake_llm):
    post_webhook(voice_client, webhook_body(voice_msg("v1")))
    post_webhook(voice_client, webhook_body(text_msg("m2", "And refunds?")))
    assert [m.role for m in fake_llm.calls[1]] == ["system", "user", "assistant", "user"]


def test_voice_reply_with_a_link_also_comes_as_text(voice_client, fake_llm, whatsapp_api):
    fake_llm.reply = "See https://paperhue.com/shipping for details."
    post_webhook(voice_client, webhook_body(voice_msg("v1")))
    assert whatsapp_api.audios == [("919876543210", "media.out")]
    assert whatsapp_api.texts == [("919876543210", fake_llm.reply)]


def test_voice_note_that_cannot_be_understood_gets_a_friendly_text(voice_client, fake_llm, fake_stt, whatsapp_api):
    fake_stt.error = NoSpeechError("silence")
    post_webhook(voice_client, webhook_body(voice_msg("v1")))
    assert whatsapp_api.texts == [("919876543210", NoSpeechError.public_message)]
    assert fake_llm.calls == []


def test_voice_note_that_cannot_be_downloaded_gets_a_friendly_text(voice_client, fake_stt, whatsapp_api):
    whatsapp_api.media_available = False
    post_webhook(voice_client, webhook_body(voice_msg("v1")))
    assert whatsapp_api.texts == [("919876543210", messages.VOICE_DOWNLOAD_FAILED)]
    assert fake_stt.received == []


def test_reply_falls_back_to_text_when_speech_fails(voice_client, fake_tts, whatsapp_api):
    fake_tts.error = RuntimeError("voice model missing")
    post_webhook(voice_client, webhook_body(voice_msg("v1")))
    assert whatsapp_api.audios == []
    assert whatsapp_api.texts == [("919876543210", "Fake answer")]


def test_other_media_mentions_voice_notes_when_voice_is_on(voice_client, whatsapp_api):
    post_webhook(voice_client, webhook_body({"id": "i1", "from": "919876543210", "type": "image", "image": {"id": "y"}}))
    assert whatsapp_api.texts == [("919876543210", messages.UNSUPPORTED_TYPE_WITH_VOICE)]
