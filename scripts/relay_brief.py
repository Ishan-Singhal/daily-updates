"""Mac-side relay: pull the brief GitHub Actions already generated and
iMessage it. No AI calls, no grading — all processing happens in the cloud
run; this Mac only delivers (Messages.app is the one thing the cloud can't do).

Run by launchd each morning (scripts/setup_launchd.sh). GitHub's scheduled
workflows often start late, so this polls until the brief shows up, and
iMessages you a warning if it never does.
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)

from fetchers.sender import send_daily_brief, send_imessage  # noqa: E402

LATEST_BRIEF = os.path.join(REPO_DIR, "briefs", "latest.json")
STATE_FILE = os.path.join(REPO_DIR, "logs", "last_relayed_date")  # logs/ is gitignored
POLL_SECONDS = 5 * 60
GIVE_UP_AFTER = timedelta(minutes=150)  # GitHub cron can lag by an hour+
ACTIONS_URL = "https://github.com/Ishan-Singhal/daily-updates/actions"


def log(msg):
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {msg}", flush=True)


def pull():
    result = subprocess.run(
        ["git", "pull", "--ff-only", "--quiet"],
        cwd=REPO_DIR, capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        log(f"git pull failed: {result.stderr.strip()}")


def already_relayed(today):
    try:
        with open(STATE_FILE) as f:
            return f.read().strip() == today
    except FileNotFoundError:
        return False


def mark_relayed(today):
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    with open(STATE_FILE, "w") as f:
        f.write(today)


def load_brief():
    try:
        with open(LATEST_BRIEF) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def main():
    today = datetime.now().strftime("%Y-%m-%d")
    if already_relayed(today):
        log(f"Brief for {today} already relayed; nothing to do.")
        return

    deadline = datetime.now() + GIVE_UP_AFTER
    while True:
        pull()
        brief = load_brief()
        if brief and brief.get("date") == today:
            log(f"Found brief generated at {brief.get('generated_at')}; sending.")
            result = send_daily_brief(brief["sms"], brief.get("full"))
            if result.get("success"):
                mark_relayed(today)
            return
        if datetime.now() >= deadline:
            break
        log(f"Today's brief not on GitHub yet (latest: {brief and brief.get('date')}); retrying in {POLL_SECONDS // 60} min.")
        time.sleep(POLL_SECONDS)

    log("Gave up waiting for today's brief.")
    send_imessage(
        f"⚠️ Daily brief for {today} never arrived from GitHub Actions. "
        f"Check the latest run: {ACTIONS_URL}"
    )


if __name__ == "__main__":
    main()
