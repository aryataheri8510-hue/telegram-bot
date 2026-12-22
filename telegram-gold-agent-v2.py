
import os
import re
import math
import time
import logging
import threading
from collections import deque
from datetime import datetime, timezone

import requests
from flask import Flask, request, jsonify
from google import genai
from google.genai import types


# ============================================================
# TELEGRAM GOLD AGENT V2
# Persian AI assistant + XAU/USD technical market analysis
# No real trading or broker execution.
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger("telegram-gold-agent")

# ---------- Required environment variables ----------

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
WEBHOOK_SECRET = os.getenv("TELEGRAM_WEBHOOK_SECRET")

missing = [
    name for name, value in [
        ("TELEGRAM_BOT_TOKEN", TELEGRAM_BOT_TOKEN),
        ("GEMINI_API_KEY", GEMINI_API_KEY),
        ("TELEGRAM_WEBHOOK_SECRET", WEBHOOK_SECRET),
    ]
    if not value
]

if missing:
    raise RuntimeError(
        "Missing required environment variables: " + ", ".join(missing)
    )

if not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", WEBHOOK_SECRET):
    raise RuntimeError("Invalid TELEGRAM_WEBHOOK_SECRET format.")

# ---------- Gemini configuration ----------

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

FALLBACK_MODELS = [
    MODEL_NAME,
    "gemini-3.5-flash-lite",
]

client = genai.Client(api_key=GEMINI_API_KEY)

# ---------- Market data configuration ----------

GOLD_SPOT_URL = "https://xaus.com/api/v1/spot"
GOLD_INTRADAY_URL = "https://xaus.com/api/v1/intraday"

HTTP_TIMEOUT = (5, 15)
MAX_QUOTE_AGE_SECONDS = 180
MAX_INTRADAY_AGE_SECONDS = 900
MIN_ANALYSIS_POINTS = 60

# ---------- Flask ----------

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024

# ---------- Telegram ----------

TELEGRAM_API = (
    f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"
)

# ---------- Conversation memory ----------

history = {}
history_lock = threading.Lock()

MAX_HISTORY_MESSAGES = 10
MAX_HISTORY_CHATS = 500

# ---------- Duplicate update protection ----------

seen_updates = set()
update_order = deque()
update_lock = threading.Lock()
MAX_SEEN_UPDATES = 2000


def remember_update(update_id):
    if update_id is None:
        return True

    with update_lock:
        if update_id in seen_updates:
            return False

        if len(update_order) >= MAX_SEEN_UPDATES:
            old_id = update_order.popleft()
            seen_updates.discard(old_id)

        update_order.append(update_id)
        seen_updates.add(update_id)

    return True


def remember_messages(chat_id, user_text, answer):
    key = str(chat_id)

    with history_lock:
        if key not in history and len(history) >= MAX_HISTORY_CHATS:
            oldest_key = next(iter(history))
            history.pop(oldest_key, None)

        updated = history.get(key, [])
        updated.extend([
            {"role": "user", "text": user_text[:3000]},
            {"role": "model", "text": answer[:3000]},
        ])

        history[key] = updated[-MAX_HISTORY_MESSAGES:]


# ============================================================
# TELEGRAM FUNCTIONS
# ============================================================

def telegram(method, payload):
    response = requests.post(
        f"{TELEGRAM_API}/{method}",
        json=payload,
        timeout=HTTP_TIMEOUT,
    )

    response.raise_for_status()

    data = response.json()

    if not data.get("ok"):
        raise RuntimeError("Telegram API returned an unsuccessful response.")

    return data


def send_text(chat_id, message):
    message = message or "متأسفانه پاسخ مناسبی تولید نشد."

    # Keep safely below Telegram's text message limit.
    while message:
        if len(message) <= 3900:
            chunk = message
            message = ""
        else:
            split_at = message.rfind("\n", 0, 3900)

            if split_at < 1000:
                split_at = 3900

            chunk = message[:split_at]
            message = message[split_at:].lstrip()

        telegram(
            "sendMessage",
            {
                "chat_id": chat_id,
                "text": chunk,
            },
        )


# ============================================================
# MARKET DATA HELPERS
# ============================================================

class MarketDataError(Exception):
    pass


def valid_number(value):
    if isinstance(value, bool):
        return False

    return (
        isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def parse_datetime(value):
    if not isinstance(value, str) or not value:
        return None

    try:
        normalized = value.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(normalized)

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    except (ValueError, TypeError):
        return None


def request_json(url, params=None):
    response = requests.get(
        url,
        params=params,
        timeout=HTTP_TIMEOUT,
        headers={"User-Agent": "TelegramGoldAgent/2.0"},
    )

    response.raise_for_status()

    data = response.json()

    if not isinstance(data, dict):
        raise MarketDataError("Invalid market API response.")

    return data


# ============================================================
# TECHNICAL INDICATORS
# ============================================================

def calculate_ema(prices, period):
    if len(prices) < period:
        return None

    alpha = 2.0 / (period + 1)

    value = sum(prices[:period]) / period

    for price in prices[period:]:
        value = (
            price * alpha
            + value * (1.0 - alpha)
        )

    return value


def calculate_rsi(prices, period=14):
    if len(prices) <= period:
        return None

    changes = [
        prices[i] - prices[i - 1]
        for i in range(1, len(prices))
    ]

    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    # Wilder's RSI smoothing.
    for i in range(period, len(changes)):
        avg_gain = (
            avg_gain * (period - 1) + gains[i]
        ) / period

        avg_loss = (
            avg_loss * (period - 1) + losses[i]
        ) / period

    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0

    rs = avg_gain / avg_loss

    return 100.0 - (100.0 / (1.0 + rs))


# ============================================================
# GET REAL GOLD MARKET DATA
# ============================================================

def get_gold_market_data():
    now = datetime.now(timezone.utc)

    spot = request_json(
        GOLD_SPOT_URL,
        params={"compact": "1"},
    )

    price = spot.get("spot_usd_oz")

    if not valid_number(price) or float(price) <= 0:
        raise MarketDataError("Invalid gold spot price.")

    price = float(price)

    state = spot.get("data_state") or {}
    state_status = state.get("status", "unknown")

    quote_age = state.get("age_seconds")
    api_updated = parse_datetime(spot.get("updated_at"))
    quote_time = parse_datetime(
        spot.get("price_as_of") or state.get("as_of")
    )

    generated_age = None

    if api_updated:
        generated_age = (now - api_updated).total_seconds()

    # Do not trust future timestamps or old cached responses.
    quote_is_fresh = (
        state_status == "fresh"
        and valid_number(quote_age)
        and 0 <= float(quote_age) <= MAX_QUOTE_AGE_SECONDS
        and generated_age is not None
        and -60 <= generated_age <= MAX_QUOTE_AGE_SECONDS
    )

    # Fetch five-minute observations.
    intraday = request_json(
        GOLD_INTRADAY_URL,
        params={
            "symbol": "xau",
            "hours": 24,
        },
    )

    intraday_state = (
        intraday.get("data_state") or {}
    ).get("status", "unknown")

    raw_points = intraday.get("points") or []

    points_by_time = {}

    for point in raw_points:
        if not isinstance(point, dict):
            continue

        timestamp = point.get("t")
        price_point = point.get("p")

        if not valid_number(timestamp):
            continue

        if not valid_number(price_point):
            continue

        if float(price_point) <= 0:
            continue

        timestamp = int(timestamp)

        # Ignore points from the future.
        if timestamp > now.timestamp() + 60:
            continue

        points_by_time[timestamp] = float(price_point)

    points = sorted(points_by_time.items())

    prices = [item[1] for item in points]

    latest_point_age = None

    if points:
        latest_point_age = (
            now.timestamp() - points[-1][0]
        )

    intraday_is_fresh = (
        intraday_state == "fresh"
        and latest_point_age is not None
        and 0 <= latest_point_age <= MAX_INTRADAY_AGE_SECONDS
    )

    ema20 = calculate_ema(prices, 20)
    ema50 = calculate_ema(prices, 50)
    rsi14 = calculate_rsi(prices, 14)

    momentum_pct = None

    if len(prices) >= 13 and prices[-13] > 0:
        momentum_pct = (
            (prices[-1] - prices[-13])
            / prices[-13]
        ) * 100.0

    analysis_ready = (
        quote_is_fresh
        and intraday_is_fresh
        and len(prices) >= MIN_ANALYSIS_POINTS
        and ema20 is not None
        and ema50 is not None
        and rsi14 is not None
    )

    return {
        "price": price,
        "quote_time": quote_time,
        "quote_age": quote_age,
        "quote_state": state_status,
        "intraday_state": intraday_state,
        "latest_point_age": latest_point_age,
        "point_count": len(prices),
        "last_sample_price": prices[-1] if prices else None,
        "ema20": ema20,
        "ema50": ema50,
        "rsi14": rsi14,
        "momentum_pct": momentum_pct,
        "analysis_ready": analysis_ready,
    }


# ============================================================
# BUILD A DETERMINISTIC GOLD ANALYSIS
# The program calculates indicators; Gemini does not invent them.
# ============================================================

def money(value):
    return f"{value:,.2f}"


def build_gold_report(data):
    lines = [
        "📊 تحلیل داده‌محور طلای جهانی (XAU/USD)",
        "",
        f"قیمت هر اونس تروا: {money(data['price'])} دلار",
        f"وضعیت قیمت: {data['quote_state']}",
        f"سن داده قیمت: {data['quote_age']} ثانیه",
    ]

    if data["quote_time"]:
        lines.append(
            "زمان ثبت قیمت: "
            + data["quote_time"].strftime("%Y-%m-%d %H:%M:%S UTC")
        )

    lines.extend([
        "",
        "منبع قیمت: XAUS",
        "منبع نمونه‌های نمودار: XAUS، بازه پنج‌دقیقه‌ای",
    ])

    if not data["analysis_ready"]:
        lines.extend([
            "",
            "⚠️ تحلیل سیگنال آماده نیست.",
            "قیمت یا نمونه‌های نمودار به‌اندازه کافی تازه و کامل نیستند.",
            "برای جلوگیری از پیشنهاد اشتباه، فعلاً BUY یا SELL صادر نمی‌کنم.",
            "کمی بعد دوباره «تحلیل طلا» را ارسال کن.",
        ])

        return "\n".join(lines)

    lines.extend([
        "",
        "📈 شاخص‌های محاسبه‌شده:",
        f"EMA20: {money(data['ema20'])}",
        f"EMA50: {money(data['ema50'])}",
        f"RSI14: {data['rsi14']:.2f}",
        f"تغییر تقریبی ۱۲ نمونه اخیر: {data['momentum_pct']:.3f}%",
        f"تعداد نمونه‌های استفاده‌شده: {data['point_count']}",
        "",
    ])

    price = data["last_sample_price"]
    ema20 = data["ema20"]
    ema50 = data["ema50"]
    rsi = data["rsi14"]

    # Overbought / oversold warnings take priority.
    if rsi >= 70:
        condition = "اشباع خرید"
        scenario = (
            "قیمت از نظر RSI در محدوده اشباع خرید است. "
            "از ورود عجولانه BUY خودداری کن."
        )

    elif rsi <= 30:
        condition = "اشباع فروش"
        scenario = (
            "قیمت از نظر RSI در محدوده اشباع فروش است. "
            "از ورود عجولانه SELL خودداری کن."
        )

    elif price > ema20 > ema50 and rsi >= 52:
        condition = "تمایل کوتاه‌مدت صعودی"
        scenario = (
            "سناریوی BUY برای بررسی بیشتر قابل توجه است؛ "
            "اما هنوز تأیید شکست مقاومت و مدیریت ریسک لازم است."
        )

    elif price < ema20 < ema50 and rsi <= 48:
        condition = "تمایل کوتاه‌مدت نزولی"
        scenario = (
            "سناریوی SELL برای بررسی بیشتر قابل توجه است؛ "
            "اما هنوز تأیید شکست حمایت و مدیریت ریسک لازم است."
        )

    else:
        condition = "روند نامشخص یا خنثی"
        scenario = (
            "در حال حاضر شرایط کافی برای انتخاب BUY یا SELL وجود ندارد. "
            "صبر برای تأیید روند منطقی‌تر است."
        )

    lines.extend([
        f"وضعیت تکنیکال: {condition}",
        "",
        "🧭 سناریوی قابل بررسی:",
        scenario,
        "",
        "⚠️ این تحلیل سیگنال قطعی نیست.",
        "این برنامه فعلاً به‌جای تعیین حد ضرر و حد سود ساختگی، "
        "از ارائه عدد تأییدنشده خودداری می‌کند.",
        "هیچ معامله واقعی اجرا نمی‌شود.",
    ])

    return "\n".join(lines)


# ============================================================
# GEMINI CHAT
# ============================================================

def make_ai_reply(chat_id, user_text):
    with history_lock:
        prior = list(history.get(str(chat_id), []))

    contents = []

    for item in prior:
        contents.append(
            types.Content(
                role=item["role"],
                parts=[
                    types.Part.from_text(text=item["text"])
                ],
            )
        )

    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=user_text)
            ],
        )
    )

    last_error = None
    result = None

    for model_name in dict.fromkeys(FALLBACK_MODELS):
        try:
            log.info("Trying Gemini model: %s", model_name)

            result = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "تو دستیار فارسی‌زبان، دوستانه و دقیق هستی. "
                        "به زبان کاربر جواب بده. "
                        "اگر اطلاعات کافی نداری، صادقانه بگو. "
                        "قیمت بازار، خبر و آمار را جعل نکن. "
                        "برای تصمیم مالی، سود را تضمین نکن. "
                        "تو اجازه اجرای معامله واقعی نداری. "
                        "پاسخ‌ها را روشن و قابل فهم بنویس."
                    ),
                    temperature=0.4,
                    max_output_tokens=900,
                ),
            )

            if result and result.text:
                break

            result = None

        except Exception as exc:
            last_error = exc
            result = None
            log.warning(
                "Gemini model %s failed (%s)",
                model_name,
                type(exc).__name__,
            )

    if result is None:
        raise RuntimeError(
            "All configured Gemini models failed."
        ) from last_error

    answer = (result.text or "").strip()

    if not answer:
        answer = "متأسفانه پاسخ مناسبی تولید نشد."

    remember_messages(chat_id, user_text, answer)

    return answer


# ============================================================
# COMMAND DETECTION
# ============================================================

def is_gold_request(text):
    normalized = text.lower().strip()

    phrases = [
        "/gold",
        "/analyze",
        "/analysis",
        "تحلیل طلا",
        "قیمت طلا",
        "تحلیل بازار طلا",
        "وضعیت طلا",
        "xauusd",
        "xau/usd",
        "تحلیل xau",
        "gold analysis",
        "gold price",
    ]

    if any(phrase in normalized for phrase in phrases):
        return True

    words = re.findall(
        r"[a-zA-Z]+|[\u0600-\u06FF]+",
        normalized,
    )

    gold_words = {
        "buy",
        "sell",
        "بای",
        "سل",
        "بخرم",
        "بفروشم",
    }

    return any(word in gold_words for word in words)


# ============================================================
# TELEGRAM HANDLERS
# ============================================================

@app.get("/")
def home():
    return "Telegram Gold Agent is running.", 200


@app.get("/health")
def health():
    return jsonify(
        status="ok",
        service="telegram-gold-agent",
    ), 200


@app.post("/webhook")
def webhook():
    supplied_secret = request.headers.get(
        "X-Telegram-Bot-Api-Secret-Token",
        "",
    )

    if supplied_secret != WEBHOOK_SECRET:
        log.warning("Rejected webhook: secret mismatch.")
        return "Unauthorized", 401

    update = request.get_json(silent=True) or {}

    if not isinstance(update, dict):
        return "OK", 200

    if not remember_update(update.get("update_id")):
        return "OK", 200

    message = (
        update.get("message")
        or update.get("edited_message")
    )

    if not isinstance(message, dict):
        return "OK", 200

    user_text = message.get("text")

    if not isinstance(user_text, str):
        return "OK", 200

    user_text = user_text.strip()

    chat_id = (message.get("chat") or {}).get("id")

    if not chat_id or not user_text:
        return "OK", 200

    command = user_text.split()[0].split("@")[0].lower()

    try:
        if command == "/start":
            send_text(
                chat_id,
                "سلام! 👋\n"
                "من دستیار هوشمند و تحلیل‌گر طلا هستم.\n\n"
                "دستورها:\n"
                "/gold - تحلیل طلای جهانی\n"
                "/help - راهنمای استفاده\n"
                "/reset - پاک کردن حافظه موقت\n\n"
                "برای تحلیل هم می‌توانی بنویسی: تحلیل طلا\n"
                "معامله واقعی انجام نمی‌دهم.",
            )
            return "OK", 200

        if command == "/help":
            send_text(
                chat_id,
                "برای دریافت تحلیل XAU/USD بنویس:\n"
                "تحلیل طلا\n\n"
                "یا دستور /gold را بفرست.\n"
                "تحلیل بر اساس قیمت و داده‌های نمودار موجود انجام می‌شود. "
                "اگر داده قدیمی یا ناقص باشد، سیگنال صادر نمی‌کنم."
            )
            return "OK", 200

        if command == "/reset":
            with history_lock:
                history.pop(str(chat_id), None)

            send_text(
                chat_id,
                "حافظه موقت گفت‌وگوی تو پاک شد."
            )
            return "OK", 200

        try:
            telegram(
                "sendChatAction",
                {
                    "chat_id": chat_id,
                    "action": "typing",
                },
            )
        except Exception as exc:
            log.warning(
                "Typing indicator failed (%s)",
                type(exc).__name__,
            )

        if is_gold_request(user_text):
            try:
                market = get_gold_market_data()
                answer = build_gold_report(market)

            except Exception as exc:
                log.error(
                    "Gold analysis failed (%s)",
                    type(exc).__name__,
                )

                answer = (
                    "⚠️ در حال حاضر دریافت اطلاعات معتبر طلا ممکن نیست.\n"
                    "برای جلوگیری از تحلیل اشتباه، BUY یا SELL پیشنهاد نمی‌دهم.\n"
                    "چند دقیقه بعد دوباره امتحان کن."
                )

            remember_messages(
                chat_id,
                user_text,
                answer,
            )

        else:
            answer = make_ai_reply(
                chat_id,
                user_text,
            )

        send_text(chat_id, answer)

    except Exception as exc:
        log.error(
            "Telegram message handling failed (%s)",
            type(exc).__name__,
        )

        try:
            send_text(
                chat_id,
                "فعلاً در پاسخ‌گویی مشکلی پیش آمده. "
                "چند لحظه دیگر دوباره امتحان کن."
            )
        except Exception:
            log.error("Could not deliver Telegram error reply.")

    return "OK", 200


# ============================================================
# REGISTER TELEGRAM WEBHOOK
# ============================================================

def register_webhook():
    public_url = os.getenv(
        "RENDER_EXTERNAL_URL",
        "",
    ).rstrip("/")

    if not public_url:
        log.warning(
            "RENDER_EXTERNAL_URL is missing; webhook registration skipped."
        )
        return

    try:
        telegram(
            "setWebhook",
            {
                "url": f"{public_url}/webhook",
                "secret_token": WEBHOOK_SECRET,
                "allowed_updates": [
                    "message",
                    "edited_message",
                ],
            },
        )

        log.info("Telegram webhook registered successfully.")

    except Exception as exc:
        log.error(
            "Webhook registration failed (%s)",
            type(exc).__name__,
        )


register_webhook()


# ============================================================
# LOCAL / RENDER STARTUP
# ============================================================

if __name__ == "__main__":
    port = int(os.getenv("PORT", "10000"))

    app.run(
        host="0.0.0.0",
        port=port,
        threaded=True,
    )
