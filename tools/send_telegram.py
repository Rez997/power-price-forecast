"""Send a text file (e.g. a research summary in docs/telegram/) to the Telegram chat."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pricefc import notify  # noqa: E402

creds = notify.credentials()
if not creds:
    raise SystemExit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are not set")
for path in sys.argv[1:]:
    text = Path(path).read_text().strip()
    for i in range(0, len(text), 4000):  # Telegram's limit is 4096 characters a message
        notify._call(creds[0], "sendMessage", {"chat_id": creds[1], "text": text[i:i + 4000]})
    print(f"Telegram: sent {path}")
