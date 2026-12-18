"""A loading page that is up within a second of starting the dashboard, while the matches load.

`python app/dashboard.py` spends most of its start-up loading results before the dashboard can answer. This module
(standard library only, so it starts instantly) serves a light page on the dashboard's own port in the meantime and
opens it in the browser. The page asks every half second whether the dashboard has taken over the port; when it has,
the page reloads itself into the real dashboard. dashboard.py stops this server just before the dashboard starts.
"""
from __future__ import annotations

import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Space Creation Explorer</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='12' fill='#eef3ec'/%3E%3Cellipse cx='24' cy='38' rx='18' ry='14' fill='#1f7a6a' fill-opacity='.25'/%3E%3Cellipse cx='24' cy='38' rx='10' ry='7.5' fill='none' stroke='#1f7a6a' stroke-width='2.5'/%3E%3Ccircle cx='24' cy='38' r='5' fill='none' stroke='#2b6a94' stroke-width='3'/%3E%3Cpath d='M28 35 L43 25' stroke='#2b6a94' stroke-width='2.5' stroke-dasharray='4 3'/%3E%3Ccircle cx='45' cy='23' r='6' fill='#2b6a94'/%3E%3Cpath d='M40 56 Q50 44 52 18' fill='none' stroke='#c8394e' stroke-width='3.5'/%3E%3Ccircle cx='53' cy='12' r='6' fill='#c8394e'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500&family=Barlow+Semi+Condensed:wght@700&display=swap" rel="stylesheet">
<style>
  :root { --paper: #f6f7f3; --ink: #1f2a24; --muted: #637068; --turf: #eef3ec; --teal-ink: #1f7a6a;
          --attack: #c8394e; --defend: #2b6a94; }
  html, body { margin: 0; height: 100%; background: var(--paper); color: var(--ink); font-family: "Barlow", sans-serif; }
  #splash { position: fixed; inset: 0; display: grid; place-items: center; }
  .splash-card { display: flex; flex-direction: column; align-items: center; gap: 10px; padding: 16px; text-align: center; }
  .splash-pitch { width: min(420px, 82vw); height: auto; background: var(--turf); border-radius: 10px; }
  .sp-line { fill: none; stroke: #b9c6b4; stroke-width: 1; }
  .sp-space { fill: rgba(200, 57, 78, .10); stroke: rgba(200, 57, 78, .45); stroke-width: .8; transform-origin: 148px 62px;
              animation: sp-open 2.4s ease-in-out infinite; }
  .sp-space2 { animation-delay: .15s; }
  .sp-ghost { fill: none; stroke: var(--defend); stroke-width: 1; stroke-dasharray: 2 2; opacity: .8; }
  .sp-att { fill: var(--attack); stroke: white; stroke-width: 1.2; animation: sp-run 2.4s ease-in-out infinite; }
  .sp-def { fill: var(--defend); stroke: white; stroke-width: 1.2; animation: sp-pull 2.4s ease-in-out infinite; }
  @keyframes sp-run { 0% { transform: translate(126px, 70px); } 55%, 100% { transform: translate(170px, 112px); } }
  @keyframes sp-pull { 0%, 10% { transform: translate(148px, 62px); } 65%, 100% { transform: translate(166px, 100px); } }
  @keyframes sp-open { 0%, 15% { transform: scale(.2); opacity: 0; } 60%, 85% { transform: scale(1); opacity: 1; }
                       100% { transform: scale(1.05); opacity: 0; } }
  .splash-title { font-family: "Barlow Semi Condensed", sans-serif; font-weight: 700; font-size: 28px; margin-top: 6px; }
  .splash-sub { color: var(--muted); font-size: 15px; }
  .splash-status { color: var(--teal-ink); font-size: 14px; margin-top: 4px; font-variant-numeric: tabular-nums; }
  .splash-note { color: var(--muted); font-size: 13px; max-width: 34em; }
  @media (prefers-reduced-motion: reduce) {
    .sp-att { animation: none; transform: translate(170px, 112px); }
    .sp-def { animation: none; transform: translate(166px, 100px); }
    .sp-space { animation: none; }
  }
</style></head>
<body>
<div id="splash" role="status" aria-live="polite">
  <div class="splash-card">
    <svg class="splash-pitch" viewBox="0 0 210 136" aria-hidden="true">
      <rect x="3" y="3" width="204" height="130" rx="2" class="sp-line"/>
      <line x1="105" y1="3" x2="105" y2="133" class="sp-line"/>
      <circle cx="105" cy="68" r="17" class="sp-line"/>
      <rect x="3" y="37" width="32" height="62" class="sp-line"/><rect x="175" y="37" width="32" height="62" class="sp-line"/>
      <ellipse cx="148" cy="62" rx="20" ry="13" class="sp-space"/>
      <ellipse cx="148" cy="62" rx="12" ry="8" class="sp-space sp-space2"/>
      <circle cx="148" cy="62" r="5" class="sp-ghost"/>
      <circle r="5" class="sp-def"/><circle r="5" class="sp-att"/>
    </svg>
    <div class="splash-title">Space Creation Explorer</div>
    <div class="splash-sub">Pulled out of position: how off-ball movement creates space</div>
    <div class="splash-status" id="status">Loading the matches&hellip;</div>
    <div class="splash-note">This can take about a minute. The dashboard opens here by itself when it&rsquo;s ready.</div>
  </div>
</div>
<script>
  // Ask the port every half second; once the dashboard answers (instead of this page), reload into it.
  const t0 = Date.now(), status = document.getElementById("status");
  async function poll() {
    status.textContent = `Loading the matches\\u2026 ${Math.round((Date.now() - t0) / 1000)} s`;
    try {
      const r = await fetch("/_dash-layout", {cache: "no-store"});
      if (r.ok) { location.replace(location.pathname); return; }
    } catch (e) { /* the port is changing hands: keep asking */ }
    setTimeout(poll, 500);
  }
  setTimeout(poll, 500);
</script>
</body></html>
"""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path.startswith("/_dash"):            # the dashboard isn't up yet
            self.send_response(503)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):                        # keep the terminal quiet
        pass


class Splash:
    def __init__(self, port: int, open_browser: bool = True, host: str = "127.0.0.1"):
        self.url = f"http://{host}:{port}/"
        self.server = ThreadingHTTPServer((host, port), _Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        print(f"Loading page at {self.url}: loading can take about a minute; the dashboard opens there by itself "
              "when it's ready", flush=True)
        if open_browser:
            threading.Timer(0.3, lambda: webbrowser.open(self.url)).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def start(port: int, open_browser: bool = True):
    """Serve the loading page on `port`, or return None if the port is taken (then the dashboard starts as usual)."""
    try:
        return Splash(port, open_browser)
    except OSError as e:
        print(f"Loading page skipped ({e}).", flush=True)
        return None
