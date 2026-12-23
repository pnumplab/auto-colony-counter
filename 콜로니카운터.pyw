"""콜로니 카운터를 프로그램처럼 엽니다.

검은 창 없이 앱을 켜고, 주소창이 없는 전용 창으로 보여 주고, 그 창을 닫으면 앱도 끕니다.
"콜로니 카운터" 바로가기가 이 파일을 실행합니다. 문제가 생기면 실행.bat으로 열어 오류 글을 확인하세요.
"""
import argparse
import ctypes
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
LOG_FILE = FOLDER / "실행기록.log"
START_TIMEOUT = 90          # 앱이 켜질 때까지 기다리는 시간(초)
HANDED_OFF_WITHIN = 4       # 창을 연 프로세스가 이보다 빨리 끝나면, 이미 떠 있던 창에 넘긴 것으로 봅니다
NO_WINDOW = 0x08000000      # 검은 창을 띄우지 않습니다

BROWSERS = (
    r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
    r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe",
    r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
    r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
    r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
)


def is_running(url):
    try:
        with urllib.request.urlopen(url + "/_stcore/health", timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


def tell(message):
    ctypes.windll.user32.MessageBoxW(None, message, "콜로니 카운터", 0x10)


def start_app(port):
    """앱을 검은 창 없이 켭니다. 출력은 실행기록.log에 남깁니다."""
    python = Path(sys.executable).with_name("python.exe")
    log = open(LOG_FILE, "w", encoding="utf-8", errors="replace")
    return subprocess.Popen(
        [
            str(python if python.exists() else sys.executable), "-m", "streamlit", "run", "Colony_counter.py",
            "--server.headless", "true", "--server.address", "127.0.0.1", "--server.port", str(port),
            "--browser.gatherUsageStats", "false",
        ],
        cwd=FOLDER, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW,
    )


def find_browser():
    for candidate in BROWSERS:
        path = Path(os.path.expandvars(candidate))
        if path.exists():
            return path
    return None


def open_window(url, profile):
    """주소창 없는 전용 창을 엽니다. 전용 창을 못 쓰면 None을 돌려주고 평소 브라우저로 엽니다."""
    browser = find_browser()
    if browser is None:
        webbrowser.open(url)
        return None

    # 창 설정과 직접 고친 내용을 따로 보관해야, 이 창을 닫는 것을 프로그램 종료로 알 수 있습니다.
    profile.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([
        str(browser), f"--app={url}", f"--user-data-dir={profile}",
        "--no-first-run", "--no-default-browser-check", "--window-size=1500,960",
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--profile", type=Path, default=Path(os.path.expandvars(r"%LOCALAPPDATA%\ColonyCounter\window")))
    options = parser.parse_args()
    url = f"http://127.0.0.1:{options.port}"

    # 이미 켜져 있으면 창만 하나 더 열고, 그 앱은 끄지 않습니다.
    app = None
    if not is_running(url):
        app = start_app(options.port)
        deadline = time.monotonic() + START_TIMEOUT
        while not is_running(url):
            if app.poll() is not None or time.monotonic() > deadline:
                if app.poll() is None:
                    app.terminate()
                tell("앱을 켜지 못했습니다.\n\n같은 폴더의 실행.bat을 더블클릭하면 무엇이 문제인지 볼 수 있습니다.\n"
                     f"자세한 내용은 {LOG_FILE.name}에 있습니다.")
                return 1
            time.sleep(0.4)

    opened = time.monotonic()
    window = open_window(url, options.profile)
    if window is None or app is None:
        return 0

    window.wait()
    # 같은 창이 이미 떠 있었다면 새 프로세스는 곧바로 끝납니다. 그때는 앱을 켜 둡니다.
    if time.monotonic() - opened >= HANDED_OFF_WITHIN:
        app.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
