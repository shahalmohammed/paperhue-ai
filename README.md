# Paperhue AI

A self-hosted AI assistant for Paperhue. It answers customer questions on
**paperhue.com** (chat bubble) and **WhatsApp** (text and voice notes, in Malayalam or English),
using only Paperhue's own information.

- **Everything runs on your own machine.** No OpenAI/Anthropic/Google, no API keys, no per-message AI cost.
- **Separate service.** paperhue.com (Astro) only shows the chat bubble; this service does all the AI work.

```
paperhue.com (Astro)  ── chat bubble ──┐
                                       ├──▶  Paperhue AI (FastAPI)  ──▶  Ollama (AI models)
WhatsApp (Meta)       ── webhook ──────┘            │
                                                    └──▶  Qdrant (vector database of Paperhue's knowledge)
```

## Tech stack

| Part | Technology |
|---|---|
| API | **FastAPI** + Uvicorn (Python 3.11+) |
| Validation & settings | **Pydantic** + pydantic-settings |
| Chat model | **Qwen 2.5 (3B)** via **Ollama** |
| Embeddings (search by meaning) | **bge-m3** via Ollama (multilingual: Malayalam + English) |
| Vector database | **Qdrant**, embedded (a local folder), or a Qdrant server |
| Voice notes: speech → text | **faster-whisper** (Whisper large-v3-turbo + small for language detection) |
| Voice notes: text → speech | **Piper** (Malayalam + English voices), encoded to OGG/Opus with PyAV |
| HTTP client | httpx (async) |
| Tests | pytest |
| Deployment | Docker + Docker Compose |

## How it answers a question (RAG)

1. At startup, every file in `knowledge/` is split into sections and turned into
   vectors (numbers that represent meaning), stored in Qdrant.
2. A question comes in, from the website or WhatsApp.
3. The question is turned into a vector, and Qdrant finds the sections closest
   in **meaning**. "When will my order arrive?" finds "Shipping and delivery".
4. Those sections, plus the company overview, are given to the chat model with
   strict instructions: answer only from this information.
5. The reply goes back to the customer.

---

## Project structure

```
app/
├── main.py                       ← creates the FastAPI app: startup, CORS, error handling, routes
├── config.py                     ← ALL settings, read from .env and validated
├── container.py                  ← wires every part together (the only place objects are created)
├── core/                         ← shared building blocks
│   ├── types.py                  ←   ChatMessage, Channel
│   ├── errors.py                 ←   typed errors with safe customer-facing messages
│   ├── logging.py                ←   JSON logs, phone-number masking
│   └── rate_limit.py             ←   per-visitor request limit
├── llm/                          ← AI models
│   ├── base.py                   ←   LLMProvider + EmbeddingProvider interfaces
│   └── ollama.py                 ←   Ollama implementations
├── knowledge/                    ← Paperhue's information
│   ├── models.py                 ←   Document, Chunk, ScoredChunk
│   ├── loader.py                 ←   reads the knowledge/ folder
│   ├── chunker.py                ←   splits text into sections
│   ├── vector_store.py           ←   VectorStore interface + Qdrant implementation
│   ├── index.py                  ←   builds the searchable index
│   └── retriever.py              ←   finds relevant sections for a question
├── voice/                        ← voice notes
│   ├── base.py                   ←   SpeechToText + TextToSpeech interfaces
│   ├── whisper.py                ←   speech → text (faster-whisper)
│   ├── piper.py                  ←   text → speech (Piper)
│   ├── audio.py                  ←   OGG/Opus encoding (WhatsApp voice-note format)
│   └── text.py                   ←   language choice, what to say aloud
├── assistant/                    ← business logic
│   ├── service.py                ←   AssistantService: conversation in → reply out
│   ├── prompt.py                 ←   all instructions given to the AI
│   └── conversation_store.py     ←   per-customer memory (WhatsApp)
├── channels/                     ← how customers reach the assistant
│   ├── web/                      ←   POST /api/chat (schemas + router)
│   └── whatsapp/                 ←   webhook: router, service, API client, signature, payload
└── api/
    ├── dependencies.py           ←   FastAPI dependencies
    └── health.py                 ←   GET /health
knowledge/paperhue.md             ← YOUR COMPANY INFO (edit this!)
integrations/astro/               ← chat bubble to copy into paperhue.com
tests/                            ← pytest suite
Dockerfile, docker-compose.yml    ← run everything with one command
```

**Design rules**
- `AssistantService` depends only on interfaces (`LLMProvider`, `Retriever`), not on
  Ollama, Qdrant, FastAPI or WhatsApp. It can be tested and swapped freely.
- Only `config.py` reads environment variables; only `container.py` creates objects.
- Routers are thin: they validate input and call a service.
- Every error has a safe message for customers; technical details go only to logs.
- Customer phone numbers are masked in logs.

**Where to change what**

| I want to… | Change |
|---|---|
| Change what the AI knows | files in `knowledge/` (then restart) |
| Change the AI's tone / rules | `app/assistant/prompt.py` |
| Use a different model | `CHAT_MODEL` in `.env` (then `ollama pull <model>`) |
| Use another AI runtime | add a class implementing `LLMProvider`, use it in `container.py` |
| Keep WhatsApp memory after restarts | implement `ConversationStore` (Redis/SQLite), use it in `container.py` |
| Add Instagram / Telegram | new folder in `app/channels/` + register its router in `main.py` |
| Change the reply voices | `TTS_VOICE_MALAYALAM` / `TTS_VOICE_ENGLISH` in `.env` |
| Turn voice notes off | `VOICE_ENABLED=false` in `.env` |
| Change widget colours | variables at the top of `integrations/astro/chat-widget.css` |

---

## Run it on your computer

### 1. Install Ollama and the models
Install Ollama from https://ollama.com (Windows, Mac or Linux), then in a terminal:

```bash
ollama pull qwen2.5:3b          # chat model (~2 GB)
ollama pull bge-m3              # search model, understands Malayalam (~1.2 GB)
```

Low on RAM (8 GB or less)? Use `qwen2.5:1.5b` and set `CHAT_MODEL=qwen2.5:1.5b` in `.env`.

### 2. Set up Python
Requires Python 3.11 or newer.

```bash
cd paperhue-ai
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac / Linux:  source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # Windows: copy .env.example .env
```

### 3. Add Paperhue's information
Edit `knowledge/paperhue.md` (one topic per `## Heading`). You can add more files
there, such as `products.md` or `faq.md`.

### 4. Start the API
```bash
uvicorn app.main:app --reload
```

- Health check: http://localhost:8000/health (shows `"knowledge_indexed": true` when ready)
- Interactive API docs: **http://localhost:8000/docs**. Try `POST /api/chat` directly from the browser.

### 5. Add the chat bubble to paperhue.com
1. Copy the three files from `integrations/astro/` into your Astro project,
   e.g. `src/components/chat/`.
2. In the Astro site's `.env`, add:
   ```
   PUBLIC_PAPERHUE_AI_URL=http://localhost:8000
   ```
3. In your main layout, before `</body>`:
   ```astro
   ---
   import ChatWidget from "../components/chat/ChatWidget.astro";
   ---
   <ChatWidget apiUrl={import.meta.env.PUBLIC_PAPERHUE_AI_URL} />
   ```
4. Run the Astro site (`npm run dev`, port 4321), click 💬 and ask a question.

The Astro site's address must be listed in `ALLOWED_ORIGINS` in this service's `.env`
(`http://localhost:4321` is included by default).

### 6. Run the tests
```bash
pytest
```

The suite covers settings, chunking, loading, semantic retrieval (with a real
in-memory Qdrant), the assistant, memory, rate limiting, the chat API, CORS, and the
whole WhatsApp flow (verification, signatures, replies, voice notes, duplicates, errors). It uses a
fake AI, so Ollama doesn't need to be running.

---

## Run with Docker (for a server)

Starts the API, Ollama and the model download with one command:

```bash
cp .env.example .env    # set ENVIRONMENT=production and ALLOWED_ORIGINS
docker compose up -d
```

- API: `http://<server>:8000`. Put Nginx or Caddy in front for HTTPS and a domain,
  e.g. `ai.paperhue.com`.
- Ollama stays internal (not exposed to the internet).
- Edit files in `knowledge/`, then run `docker compose restart api`.
- Have an NVIDIA GPU? Uncomment the GPU section in `docker-compose.yml`.

---

## Connect WhatsApp

Uses Meta's **official** WhatsApp Business Cloud API. The AI and data stay on your
machine; only the messages travel through WhatsApp.
(Avoid unofficial "WhatsApp Web" bots: they break WhatsApp's rules and the number can be banned.)

### 1. Create the Meta app (free)
1. https://developers.facebook.com → **My Apps → Create App** → Business type / WhatsApp use case,
   and link or create Paperhue's **Meta Business account**.
2. **WhatsApp → API Setup**: Meta gives you a free **test number**. Copy into `.env`:
   - Temporary access token → `WHATSAPP_TOKEN` (expires in about 24 hours; fine for testing)
   - Phone number ID → `WHATSAPP_PHONE_NUMBER_ID`
3. Under **To**, add your own WhatsApp number as a test recipient.
4. **App settings → Basic → App secret** → `WHATSAPP_APP_SECRET`.
5. Make up a secret word → `WHATSAPP_VERIFY_TOKEN`.
6. Restart the API. `/health` should show `"whatsapp_enabled": true`.

### 2. Give your computer a public link (testing)
Install cloudflared (https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)
and run:
```bash
cloudflared tunnel --url http://localhost:8000
```
It prints a link like `https://random-words.trycloudflare.com`. It changes on every restart.

### 3. Point Meta to it
Meta app → **WhatsApp → Configuration → Webhook → Edit**:
- Callback URL: `https://random-words.trycloudflare.com/api/whatsapp/webhook`
- Verify token: your `WHATSAPP_VERIFY_TOKEN`
- **Verify and save**, then subscribe to the **messages** field.

### 4. Test
Message the test number from your phone. The first reply may take 10–30 seconds
while the model loads.

### Going live
- Add Paperhue's real business number in WhatsApp Manager (not used in the normal
  WhatsApp app) and complete business verification.
- Create a permanent token: Business Settings → **System users** → generate a token with
  `whatsapp_business_messaging` permission.
- Pricing: Meta charges small per-message fees for replies depending on the current rules:
  https://developers.facebook.com/documentation/business-messaging/whatsapp/pricing

**Behaviour:** remembers each customer's last few messages for 30 minutes, answers voice
notes with voice notes (see below), replies politely to images and other media ("please type
or say your question"), answers Meta instantly and replies in the background, ignores
duplicate deliveries, and rejects requests without a valid signature.

---

## Voice notes (WhatsApp)

Send a voice note in **Malayalam or English** and the assistant answers with a voice note.
Everything runs on your machine; no speech API or per-minute cost.

```
voice note ─▶ download from Meta ─▶ Whisper (speech → text) ─▶ assistant ─▶ Piper (text → speech) ─▶ voice note
```

1. **Which language?** A small Whisper model listens first. English → English; anything else →
   Malayalam (Whisper often mistakes Malayalam for Tamil, so this rule is safer than trusting it).
2. **Writing it down.** Whisper `large-v3-turbo` writes the words in that language. It is the smallest
   model that writes Malayalam properly; `small` is much faster but turns Malayalam into gibberish.
3. **Answering.** The text goes to the assistant like a typed message, in the same conversation.
4. **Speaking.** Replies in Malayalam script use the Malayalam voice, everything else the English voice.
   Links and emoji are skipped when speaking. If the reply has a link or email, it is also sent as
   text so the customer can tap it. If speaking fails, the reply is sent as text.

**Setup:** `VOICE_ENABLED=true` in `.env` (the default in `.env.example`), then restart.
The first start downloads the models (~2 GB) into `data/voice-models/`; the log says
`voice models ready` when done. `/health` shows `"whatsapp_voice_enabled": true`.

**Speed:** on a normal CPU a short voice note takes about 10–20 seconds to understand, plus
the usual answer time. Speaking the reply takes under a second.

**Malayalam answers:** the voice side understands and speaks Malayalam, but the *written answer*
comes from the chat model. `qwen2.5:3b` understands Malayalam only a little and often answers in
English. For better Malayalam answers use a bigger model, such as `CHAT_MODEL=qwen2.5:7b`
or `gemma3:4b` (then `ollama pull <model>`).

---

## API reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, models, knowledge index, WhatsApp and voice on/off |
| POST | `/api/chat` | Website chat. Body: `{"messages":[{"role":"user","content":"..."}]}` → `{"reply":"..."}` |
| GET | `/api/whatsapp/webhook` | Meta's webhook verification |
| POST | `/api/whatsapp/webhook` | Incoming WhatsApp messages |

Errors always look like `{"error": "<message safe to show customers>", "code": "<CODE>"}`.

## Settings (.env)

See `.env.example`. The most important ones:

| Setting | Default | Meaning |
|---|---|---|
| `CHAT_MODEL` | `qwen2.5:3b` | Ollama chat model |
| `EMBEDDING_MODEL` | `bge-m3` | Ollama search model (must understand your customers' languages) |
| `OLLAMA_URL` | `http://localhost:11434` | Where Ollama runs |
| `ALLOWED_ORIGINS` | `http://localhost:4321` | Websites allowed to use the chat API |
| `RATE_LIMIT_PER_MINUTE` | `20` | Messages per visitor per minute |
| `ENVIRONMENT` | `development` | `production` hides `/docs` |
| `QDRANT_URL` | *(empty)* | Empty = embedded database in `data/qdrant` |
| `RETRIEVAL_MIN_SCORE` | `0.2` | How similar a section must be to be used (0–1). Tuned for `bge-m3` |
| `VOICE_ENABLED` | `false` | Answer WhatsApp voice notes with voice notes |
| `VOICE_LANGUAGES` | `ml,en` | Languages customers speak; the first is used when unsure |
| `WHISPER_MODEL` | `large-v3-turbo` | Speech-to-text model |
| `WHISPER_DETECT_MODEL` | `small` | Model that only picks the language (empty = use `WHISPER_MODEL`) |
| `VOICE_MAX_SECONDS` | `120` | Longer voice notes get a polite "please send a shorter one" |
| `TTS_VOICE_MALAYALAM` | `ml_IN-meera-medium` | Malayalam voice (male: `ml_IN-arjun-medium`) |
| `TTS_VOICE_ENGLISH` | `en_US-lessac-medium` | English voice |
| `VOICE_REPLY_WITH_TEXT` | `false` | Also send the reply as text under every voice note |

## Troubleshooting

- **"The assistant is offline"**: Ollama isn't running. Open the Ollama app or run `ollama serve`.
- **Model not found**: run `ollama pull qwen2.5:3b` and `ollama pull bge-m3`.
- **Malayalam questions get "not sure" answers**: the search model must understand Malayalam. Keep `EMBEDDING_MODEL=bge-m3` (`nomic-embed-text` only understands English).
- **Chat bubble shows "couldn't connect"**: is the API running? Is your site in `ALLOWED_ORIGINS`?
- **Answers say "not sure"**: add the information to `knowledge/`, restart, and ask again.
- **Slow answers**: use `qwen2.5:1.5b`, a faster CPU, or a GPU.
- **Voice notes get a "please type" reply**: `VOICE_ENABLED` isn't `true`, or the API wasn't restarted.
- **Voice note misunderstood**: speak close to the phone in a quiet place. If English is
  often heard as Malayalam, put `en` first in `VOICE_LANGUAGES`.
- **Windows warning about "symlinks"** when models download: harmless, the models just take a bit more disk space.




To stop everything
AI window (uvicorn): click it and press Ctrl + C.
Cloudflared window: click it and press Ctrl + C.
Ollama: you can leave it running, since it uses almost nothing when idle. To stop it fully, right-click the llama icon near the clock and choose Quit Ollama.

You can then close the PowerShell windows.

To start again

1. Ollama. If you quit it, open Ollama from the Start menu. You can check that it's running at http://localhost:11434.

2. Start the AI (PowerShell window 1):

powershell
cd path\to\paperhue-ai
.venv\Scripts\activate
uvicorn app.main:app --reload

Replace path\to\paperhue-ai with your project folder. Wait for Application startup complete.

3. Start the tunnel (PowerShell window 2):

powershell
cloudflared tunnel --url http://localhost:8000

Copy the new https://....trycloudflare.com link.

4. Update Meta with the new link. This is needed every time, because the link changes on each restart:

In your Meta app, go to Step 2. Production setup → Configure Webhooks.
Set Callback URL to https://NEW-LINK.trycloudflare.com/api/whatsapp/webhook, keep the same verify token, and click Verify and save.

5. If more than about 24 hours have passed, generate a new token (Step 1. Try it out → Generate token), put it in .env, and restart the AI. The permanent System User token removes this step.

You don't need to repeat the model downloads, the Python setup, publishing the app, or the "subscribed_apps" command. Those were one-time steps.

To avoid steps 4 and 5 entirely, you can later use a permanent token plus a fixed tunnel address like ai.paperhue.com, which works if paperhue.com's domain is on Cloudflare. Then restarting is just steps 1–3.