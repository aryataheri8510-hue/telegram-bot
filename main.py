import os
import re
import threading
import logging
import requests
from flask import Flask, request, jsonify
from google import genai
from google.genai import types

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("telegram-ai-bot")

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
WEBHOOK_SECRET = os.environ["TELEGRAM_WEBHOOK_SECRET"]
# Prefer Google's lighter model; keep the existing model as a fallback.
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [
    MODEL_NAME,
    "gemini-3.8-flash",
]

if not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", WEBHOOK_SECRET):
    raise RuntimeError("TELEGRAM_WEBHOOK_SECRET must contain 1-256 letters, numbers, _ or -")

client = genai.Client(api_key=GEMINI_API_KEY)
app = Flask(__name__)

# Temporary memory: last 10 user/assistant messages per Telegram chat.
# Render's free service has an ephemeral filesystem and may restart, so this
# in-memory history is cleared whenever the process restarts.
history = {}
history_lock = threading.Lock()

TELEGRAM_API = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"


def telegram(method, payload):
    response = requests.post(f"{TELEGRAM_API}/{method}", json=payload, timeout=30)
    response.raise_for_status()
    data = response.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram API error: {data}")
    return data


def send_text(chat_id, text):
    # Telegram message limit is 4096 characters.
    text = (text or "متأسفانه نتونستم جواب بسازم. دوباره امتحان کن.")[:4000]
    telegram("sendMessage", {"chat_id": chat_id, "text": text})


def make_ai_reply(chat_id, user_text):
    with history_lock:
        prior = list(history.get(str(chat_id), []))

    contents = []
    for item in prior:
        contents.append(
            types.Content(role=item["role"], parts=[types.Part.from_text(text=item["text"])])
        )
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_text)]))

    result = None
    last_error = None
    for model_name in dict.fromkeys(FALLBACK_MODELS):
        try:
            log.info("Trying Gemini model: %s", model_name)
            result = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are a helpful, friendly Telegram assistant. "
                        "Reply in the same language as the user. Be clear and concise. "
                        "If you are unsure, say so instead of inventing facts."
                    ),
                    temperature=0.7,
                    max_output_tokens=800,
                ),
            )
            break
        except Exception as exc:
            last_error = exc
            log.warning("Gemini model %s failed: %s", model_name, exc)

    if result is None:
        log.error("All configured Gemini models failed")
        raise last_error

    answer = (result.text or "").strip()
    if not answer:
        answer = "متأسفانه پاسخ مناسبی تولید نشد. لطفاً دوباره سؤال کن."

    # Store the latest 10 messages total (user + assistant).
    with history_lock:
        updated = history.get(str(chat_id), []) + [
            {"role": "user", "text": user_text},
            {"role": "model", "text": answer},
        ]
        history[str(chat_id)] = updated[-10:]
    return answer


@app.get("/")
def home():
    return "Telegram AI bot is running.", 200


@app.get("/health")
def health():
    return jsonify(status="ok"), 200


@app.post("/webhook")
def webhook():
    supplied_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    if supplied_secret != WEBHOOK_SECRET:
        return "Unauthorized", 401

    update = request.get_json(silent=True) or {}
    message = update.get("message") or update.get("edited_message")
    if not message or not message.get("text"):
        return "OK", 200

    chat_id = (message.get("chat") or {}).get("id")
    user_text = message.get("text", "").strip()
    if not chat_id or not user_text:
        return "OK", 200

    if user_text == "/start":
        send_text(chat_id, "سلام! من دستیار هوشمندت هستم. هر سؤالی داری بپرس 😊")
        return "OK", 200
    if user_text == "/reset":
        with history_lock:
            history.pop(str(chat_id), None)
        send_text(chat_id, "حافظه موقت گفت‌وگوی تو پاک شد.")
        return "OK", 200

    try:
        telegram("sendChatAction", {"chat_id": chat_id, "action": "typing"})
        answer = make_ai_reply(chat_id, user_text)
        send_text(chat_id, answer)
    except Exception:
        log.exception("Failed to handle Telegram message")
        try:
            send_text(chat_id, "فعلاً در پاسخ‌گویی مشکلی پیش اومده. چند لحظه دیگه دوباره امتحان کن.")
        except Exception:
            log.exception("Could not send error message")
    return "OK", 200


def register_webhook():
    public_url = os.getenv("RENDER_EXTERNAL_URL", "").rstrip("/")
    if not public_url:
        log.warning("RENDER_EXTERNAL_URL is not set; webhook registration skipped.")
        return
    try:
        telegram("setWebhook", {
            "url": f"{public_url}/webhook",
            "secret_token": WEBHOOK_SECRET,
            "allowed_updates": ["message", "edited_message"],
        })
        log.info("Telegram webhook registered.")
    except Exception:
        log.exception("Webhook registration failed")


# Render supplies this URL after creating the web service.
register_webhook()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "10000"))
    app.run(host="0.0.0.0", port=port)
