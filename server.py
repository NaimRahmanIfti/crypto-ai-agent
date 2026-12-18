"""Zero-dependency HTTP server: JSON API + static web UI.

    python3 server.py            # http://localhost:8000
    PORT=9000 python3 server.py

API
    GET /api/universe
    GET /api/analyze?symbol=BTC&asset=crypto&interval=1d&horizon=1
    GET /api/quote?symbol=BTC&asset=crypto
    GET /api/macro              # world-economy regime (FRED + cross-asset ETFs)
    GET /api/crypto_regime      # crypto market regime (0-100)
    GET /api/version            # code fingerprints: the page offers a reload after an update
    GET /api/health             # probe every data source
    GET /api/report             # latest offline evaluation (scripts/evaluate.py)
"""

from __future__ import annotations

import errno
import gzip
import hashlib
import json
import math
import os
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer as BaseHTTPServer
from urllib.parse import parse_qs, urlparse

import hmac
from http.cookies import SimpleCookie

import requests

from engine import auth, privacy
from engine import data as D
from engine import journal, markets, news
from engine.feeds import HUB
from engine.macro import calendar, crypto_regime, crypto_regime_peek, macro_peek, macro_snapshot
from engine.agents import paper as paper_mod
from engine.agents.workspaces import Workspaces
from engine.agents.config import state_path
from engine import paper_jobs
from engine.mtf import matrix as mtf_matrix
from engine.pipeline import analyze, _analysis_work
from engine.work_cache import BusyError, WorkCache

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(ROOT, "web")
REPORT = os.path.join(ROOT, "reports", "evaluation.json")
INTERVALS = {"crypto": ["1m", "3m", "5m", "15m", "30m", "1h", "4h", "1d"],
             "stock": ["1m", "3m", "5m", "15m", "30m", "1h", "1d"]}


def _sources(exts: tuple) -> list[str]:
    out = [__file__] if ".py" in exts else []
    for base in ("engine", "web"):
        for dirpath, dirs, files in os.walk(os.path.join(ROOT, base)):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            out += [os.path.join(dirpath, f) for f in files if f.endswith(exts)]
    return sorted(out)


def _hash(exts: tuple) -> str:
    """Content hash (not timestamps): only real edits count as a change."""
    h = hashlib.sha1()
    for p in _sources(exts):
        try:
            with open(p, "rb") as f:
                h.update(p.encode() + b"\0" + f.read())
        except OSError:
            pass
    return h.hexdigest()[:12]


PUBLIC_ORIGIN = privacy.deployment_origin(os.environ)
COOKIE = "__Host-qa_session" if PUBLIC_ORIGIN else "qa_session"
EXPORTS = os.environ.get("QUANT_PRIVATE_EXPORTS") == "1"
APP_FILES = {"/", "/index.html", "/app.js", "/charts.js", "/chart-tools.js",
             "/scene3d.js", "/vendor/three.module.min.js", "/vendor/THREE-LICENSE.txt"}
PUBLIC_FILES = {"/auth.html", "/auth.js", "/styles.css"}   # what the sign-in pages need, nothing more
ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1"} | {h.strip().lower() for h in os.environ.get("ALLOWED_HOSTS", "").split(",") if h.strip()}
SECURITY_HEADERS = {
    "Content-Security-Policy": ("default-src 'self'; script-src 'self'; object-src 'none'; form-action 'self'; "
                                "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
                                "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"),
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
}

PY_HASH = _hash((".py",))
WEB_HASH = [_hash((".js", ".html", ".css"))]
RELOAD_ERROR = [None]
_mtf_work = WorkCache(capacity=128, workers=4)
STARTED_AT = time.time()


def code_watcher(every: float = 2.0):
    """Reload the server by itself when its Python code changes, so a stale process can't
    keep serving old code. New code is compiled first: a syntax error keeps the old,
    working server running and reports the error instead of crashing."""
    import py_compile
    while True:
        time.sleep(every)
        try:
            WEB_HASH[0] = _hash((".js", ".html", ".css"))  # page offers a reload when this changes
            if _hash((".py",)) == PY_HASH:
                RELOAD_ERROR[0] = None
                continue
            for p in _sources((".py",)):
                py_compile.compile(p, doraise=True)
            print("\nCode changed: reloading the server with the new version...\n", flush=True)
            os.execv(sys.executable, [sys.executable] + sys.argv)
        except py_compile.PyCompileError as e:
            msg = str(e).strip().splitlines()[-1][:200]
            if RELOAD_ERROR[0] != msg:
                print(f"Not reloading: the new code has an error, still serving the previous version.\n  {msg}", flush=True)
            RELOAD_ERROR[0] = msg
        except Exception as e:
            print(f"code watcher: {e}", flush=True)


def _clean(o):
    """JSON can't carry NaN/inf - replace with null."""
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


class ThreadingHTTPServer(BaseHTTPServer):
    """Bound accepted work independently of the expensive model worker limit."""
    request_queue_size = 128

    def __init__(self, *args, **kwargs):
        self.limit = max(1, min(96, int(os.getenv('QUANT_HTTP_WORKERS', '64'))))
        self.slots = threading.BoundedSemaphore(self.limit)
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            try:
                request.settimeout(.1)
                request.sendall(b'HTTP/1.0 503 Service Unavailable\r\nRetry-After: 3\r\n'
                                b'Connection: close\r\nContent-Length: 0\r\n\r\n')
            finally:
                self.shutdown_request(request)
            return
        try:
            request.settimeout(15)
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


_encoded = WorkCache(capacity=32, workers=16)


def encode_json(obj, gzip_ok):
    body = json.dumps(_clean(obj), separators=(",", ":")).encode()
    gz = gzip_ok and len(body) > 1024
    return (gzip.compress(body, compresslevel=5) if gz else body), gz


def analysis_body(result, gzip_ok):
    # Keep the source alive so its identity cannot be reused for a different result.
    # Always call analyze first so this optimization cannot extend market freshness.
    return _encoded.run(('analysis', id(result), gzip_ok), 60,
                        lambda: (result, encode_json(result, gzip_ok)))[1]


def report_body(gzip_ok):
    st = os.stat(REPORT)
    def read():
        with open(REPORT) as f:
            return encode_json(json.load(f), gzip_ok)
    return _encoded.run(('report', REPORT, st.st_ino, st.st_mtime_ns, st.st_size, gzip_ok), 60, read)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=WEB, **kw)

    def end_headers(self):
        # Never let the browser keep a stale copy of the UI after an update.
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-store, must-revalidate")
        for k, v in SECURITY_HEADERS.items():
            self.send_header(k, v)
        if PUBLIC_ORIGIN:
            self.send_header("Strict-Transport-Security", "max-age=31536000")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()")
        super().end_headers()

    # ------------------------------------------------------------ auth gate --
    def _client_ip(self) -> str:
        return self.client_address[0] if self.client_address else ""

    def _host_ok(self) -> bool:
        """Only answer to our own host names: blocks DNS-rebinding attacks, where a malicious
        site points its own domain at 127.0.0.1 to reach this server from your browser."""
        hosts = self.headers.get_all("Host", [])
        host = privacy.origin(hosts[0], host=True) if len(hosts)==1 else None
        if not host:
            return False
        if PUBLIC_ORIGIN:
            if self.path in ("/readyz", "/livez") and host[0] == "127.0.0.1":
                return True
            return (hosts[0].lower() == PUBLIC_ORIGIN[8:] and
                    self.headers.get_all("X-Forwarded-Proto") == ["https"])
        return host[0] in ALLOWED_HOSTS

    def _origin_ok(self):
        origins = self.headers.get_all("Origin", [])
        if PUBLIC_ORIGIN:
            return origins == [PUBLIC_ORIGIN]
        if not origins:
            return True
        if len(origins) != 1 or not privacy.origin(origins[0]):
            return False
        return origins[0].lower() == self._base().lower()

    def _token(self) -> str | None:
        c = SimpleCookie()
        try:
            c.load(self.headers.get("Cookie") or "")
        except Exception:
            return None
        m = c.get(COOKIE)
        return m.value if m else None

    def _session(self):
        if not hasattr(self, "_sess"):
            self._sess = auth.session(self._token())
        return self._sess

    def _cookie(self, token: str | None) -> str:
        secure = "; Secure" if PUBLIC_ORIGIN or os.environ.get("SECURE_COOKIES") == "1" else ""
        if token is None:
            return f"{COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict{secure}"
        return f"{COOKIE}={token}; Path=/; Max-Age={auth.SESSION_MAX}; HttpOnly; SameSite=Strict{secure}"

    def _redirect(self, loc: str):
        self.send_response(302)
        self.send_header("Location", loc)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _body(self) -> dict:
        lengths = self.headers.get_all("Content-Length", [])
        if (len(lengths)!=1 or not lengths[0].isascii() or not lengths[0].isdigit()
                or len(lengths[0])>6 or "Transfer-Encoding" in self.headers
                or self.headers.get_content_type() != "application/json"):
            raise auth.AuthError("Expected a JSON request with a valid size.")
        n = int(lengths[0])
        if n > 16_384:
            raise auth.AuthError("Request too large.")
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, RecursionError):
            raise auth.AuthError("Malformed request.")
        if not isinstance(data, dict):
            raise auth.AuthError("Malformed request.")
        return data

    def _serve_auth_page(self):
        self.path = "/auth.html"
        return super().do_GET()

    def log_message(self, fmt, *args):
        # Never log raw URLs, query parameters, submitted content or cookies.
        pass

    def do_HEAD(self):
        self.send_error(405)

    def list_directory(self, path):
        self.send_error(404)

    def _internal_error(self, exc):
        ref = os.urandom(6).hex()
        print(f"Request {ref} failed ({type(exc).__name__})", file=sys.stderr)
        return self._json({"error": "Request failed.", "reference": ref}, 500)

    def log_error(self, fmt, *args):
        pass  # 404s for optional files (favicon, local three.js) are expected - keep the console clean

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser navigated away mid-response; nothing to do

    def _json(self, obj, code=200, cookie: str | None = None):
        return self._send_json(encode_json(obj, self._accept_gzip()), code, cookie)

    def _accept_gzip(self):
        return 'gzip' in self.headers.get('Accept-Encoding', '')

    def _send_json(self, encoded, code=200, cookie=None):
        body, gz = encoded
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if not self._host_ok():
            return self._json({"error": "Unknown host."}, 421)
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/livez":
            return self._json({"alive": True})
        if url.path == "/readyz":
            try:
                ready = auth.has_users() and os.access(os.path.dirname(auth.db_path()), os.W_OK)
                if ready and "QUANT_PAPER_DSN_FILE" in os.environ:
                    from engine.agents.pg_paper import connect, verify_role
                    with connect() as db:
                        verify_role(db)
                    ready = not D.DEMO
            except Exception:
                ready = False
            return self._json({"ready": ready}, 200 if ready else 503)
        # ---- public: only what's needed to sign in, accept an invite or set up the first admin
        if url.path in ("/login", "/setup", "/accept"):
            return self._serve_auth_page()
        if url.path in PUBLIC_FILES:
            return super().do_GET()
        if url.path == "/api/auth/status":
            return self._json({"needs_setup": not auth.has_users(), "signed_in": bool(self._session())})
        if url.path == "/api/auth/invite_info":
            return self._json({"valid": False}, 405)
        # ---- everything else needs a signed-in, invited user
        sess = self._session()
        if not sess:
            if url.path.startswith("/api/"):
                return self._json({"error": "Sign in required.", "signin": True}, 401)
            return self._redirect("/setup" if not auth.has_users() else "/login")
        user, csrf = sess
        if not url.path.startswith("/api/"):
            if url.path not in APP_FILES:
                return self._json({"error": "not found"}, 404)
            return super().do_GET()
        try:
            if url.path in ("/api/health", "/api/performance") and user["role"] != "admin":
                raise auth.AuthError("Administrator access required.")
            if url.path == "/api/auth/me":
                return self._json({"user": auth.public(user), "csrf": csrf, "exports": EXPORTS, "admin_mfa": bool(PUBLIC_ORIGIN)})
            if url.path == "/api/auth/people":
                return self._json(auth.list_people(user))
            if url.path == "/api/auth/audit":
                return self._json({"events": auth.recent_audit(user)})
        except auth.AuthError as e:
            return self._json({"error": str(e)}, 403)
        try:
            if url.path == "/api/universe":
                return self._json({"crypto": D.CRYPTO_SYMBOLS, "stock": D.STOCK_SYMBOLS, "intervals": INTERVALS,
                                   "all": {"crypto": D.CRYPTO_ALL, "stock": D.STOCK_ALL}, "demo": D.DEMO})
            if url.path == "/api/version":
                # The server reloads itself on Python changes; the page compares these to decide
                # whether to offer a one-click reload of the page itself.
                return self._json({"started_at": STARTED_AT, "py": PY_HASH, "web": WEB_HASH[0],
                                   "reload_error": RELOAD_ERROR[0]})
            if url.path == "/api/performance":
                return self._json({"analysis": _analysis_work.status(), "mtf": _mtf_work.status(),
                                   "encoding": _encoded.status(), "providers": D.provider_status()})
            if url.path == "/api/health":
                return self._json(D.health())
            if url.path == '/api/forward/health':
                from engine.forward_worker import health
                return self._json(health())
            if url.path == '/api/forward':
                from engine.validation import forward_report
                report = forward_report(repetitions=200)
                report.pop("storage", None)
                return self._json(report)
            if url.path == '/api/news/evidence':
                from engine.news import evidence_report
                return self._json(evidence_report())
            if url.path == '/api/feeds':
                return self._json(HUB.status())
            if url.path == "/api/macro":  # never blocks: the page polls until the build lands
                m = macro_peek()
                return self._json(m if m is not None else {
                    "ok": False, "building": True, "calendar": calendar(), "components": [], "economy": [],
                    "news": {"items": []}, "note": "Collecting world-economy data from FRED, Treasury, BLS and markets."})
            if url.path == "/api/crypto_regime":
                c = crypto_regime_peek()
                return self._json(c if c is not None else {"ok": False, "building": True})
            if url.path == "/api/markets":
                asset = q.get("asset", "crypto")
                if asset not in INTERVALS:
                    return self._json({"error": "Unknown asset class."}, 400)
                return self._json(markets.screener(
                    asset, q=q.get("q", "")[:40], sort=q.get("sort", "rank"), desc=q.get("desc") == "1",
                    offset=max(0, int(q.get("offset", 0))), limit=min(200, max(1, int(q.get("limit", 50)))),
                    signal=q.get("signal", ""), sector=q.get("sector", "")[:60]))
            if url.path == "/api/news":
                topic = q.get("topic", "markets")
                if topic not in news.FEEDS:
                    return self._json({"error": f"Topic must be one of {', '.join(news.FEEDS)}."}, 400)
                return self._json(news.feed(topic))
            if url.path in ("/api/agents", "/api/paper", "/api/agents/navigate"):
                desk = WORKSPACES.for_user(user)
            if url.path == "/api/agents":
                st = {k: v for k, v in desk.state.items() if k != "last"}
                return self._json({"roster": desk.roster(), "state": st, "result": desk.state["last"],
                                   "rung": desk.rung[-20:], "rules": agent_rules()})
            if url.path == "/api/paper":
                return self._json(desk.paper.stats() | {"scheduler_enabled": PAPER_SCHEDULER and JOBS is not None,
                                                        "scan_job": JOBS.status(desk.owner_key) if JOBS else None,
                                                        "desk": {k: v for k, v in desk.state.items() if k != "last"},
                                                        "every_minutes": agent_rules()["paper_every_minutes"],
                                                        "market_open": paper_mod.market_open()})
            if url.path in ("/api/agents/run", "/api/agents/thesis", "/api/paper/auto", "/api/paper/check", "/api/paper/acknowledge"):
                return self._json({"error": "Use POST for actions that change data."}, 405)
            if url.path == "/api/agents/navigate":
                return self._json(desk.agents["navigator"].route(q.get("q", "")[:200]))
            if url.path == "/api/journal":
                since = journal.policy_since() if q.get("since") == "rules" else None
                return self._json(journal.track_record(q.get("asset") or None, (q.get("symbol") or "").upper() or None, since))
            if url.path == "/api/report":
                if os.path.exists(REPORT):
                    return self._send_json(report_body(self._accept_gzip()))
                return self._json({"error": "No universe scan yet. Run: python3 scripts/evaluate.py"}, 404)
            asset = q.get("asset", "crypto")
            symbol = q.get("symbol", "BTC").upper()
            if asset not in INTERVALS or not symbol.replace("-", "").replace(".", "").isalnum() or len(symbol) > 12:
                return self._json({"error": "Unknown symbol or asset class."}, 400)
            if url.path == "/api/analyze":
                interval = q.get("interval", "1d")
                if interval not in INTERVALS[asset]:
                    return self._json({"error": f"Interval must be one of {', '.join(INTERVALS[asset])}."}, 400)
                horizon = max(1, min(20, int(q.get("horizon", 1))))
                result = analyze(symbol, asset, interval, horizon)
                return self._send_json(analysis_body(result, self._accept_gzip()))
            if url.path == "/api/mtf":  # timeframe table refreshes every minute without re-running the model
                return self._json(_mtf_work.run(
                    (symbol, asset, D.DEMO, int(time.time() // 60)), 20, lambda: mtf_matrix(symbol, asset)))
            if url.path == "/api/quote":
                return self._json(D.quote(D.Instrument(symbol, asset, "1d")))
            return self._json({"error": "not found"}, 404)
        except auth.AuthError as e:
            return self._json({"error": str(e)}, 403)
        except BusyError as e:
            self.send_response(503)
            self.send_header("Retry-After", "3")
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(e)}).encode())
            return
        except D.DataError as e:
            message = "Market data unavailable. Retry shortly." if PUBLIC_ORIGIN else f"Market data unavailable: {e}"
            return self._json({"error": message}, 502)
        except (BrokenPipeError, ConnectionResetError):
            return
        except requests.RequestException as e:  # any network call that slipped past DataError
            if PUBLIC_ORIGIN:
                return self._json({"error": "Market provider unavailable."}, 502)
            return self._json({"error": str(D.net_error(str(getattr(e.request, "url", "") or "data source"), e))}, 502)
        except Exception as e:
            return self._internal_error(e)

    def do_POST(self):
        if not self._host_ok():
            return self._json({"error": "Unknown host."}, 421)
        if not self._origin_ok():
            return self._json({"error": "Cross-site request refused."}, 403)
        path, ip = urlparse(self.path).path, self._client_ip()
        try:
            b = self._body()
            if path.startswith('/api/auth/') or path == '/api/paper/export':
                for key, value in b.items():
                    expected = {"user_id": int, "disabled": bool}.get(key, str)
                    if type(value) is not expected or (expected is int and not 0 < value < 2**63):
                        raise auth.AuthError("Invalid account request.")
            if path == "/api/auth/invite_info":
                info = auth.invite_info(b.get("token", ""))
                return self._json({"valid": bool(info), **({"email": info["email"], "purpose": info["purpose"]} if info else {})})
            # ---- public: sign in, accept an invite, create the first admin
            if path == "/api/auth/login":
                tok, user = auth.login(b.get("email", ""), b.get("password", ""), ip,
                                       self.headers.get("User-Agent", ""), b.get("code", ""))
                return self._json({"user": auth.public(user)}, cookie=self._cookie(tok))
            if path == "/api/auth/setup":
                if PUBLIC_ORIGIN:
                    return self._json({"error":"Local setup only."}, 403)
                auth.create_first_admin(b.get("token", ""), b.get("email", ""), b.get("name", ""), b.get("password", ""), ip)
                tok, user = auth.login(b.get("email", ""), b.get("password", ""), ip, self.headers.get("User-Agent", ""))
                return self._json({"user": auth.public(user)}, cookie=self._cookie(tok))
            if path == "/api/auth/accept":
                if PUBLIC_ORIGIN:
                    info = auth.invite_info(b.get("token",""))
                    if info and info["purpose"] == "invite" and info["role"] == "admin":
                        raise auth.AuthError("Administrator enrollment is local only.")
                u = auth.accept_invite(b.get("token", ""), b.get("name", ""), b.get("password", ""), ip)
                if u.get("totp"):
                    return self._json({"user": auth.public(u), "next": "/login"})
                tok, user = auth.login(u["email"], b.get("password", ""), ip, self.headers.get("User-Agent", ""))
                return self._json({"user": auth.public(user)}, cookie=self._cookie(tok))
            # ---- everything else: a signed-in user, with this session's CSRF token
            sess = self._session()
            if not sess:
                return self._json({"error": "Sign in required.", "signin": True}, 401)
            user, csrf = sess
            sent = self.headers.get("X-CSRF-Token") or ""
            if not sent.isascii() or not hmac.compare_digest(sent, csrf):
                auth.audit("csrf_denied", user["email"], ip)
                return self._json({"error": "Missing or wrong security token. Reload the page."}, 403)
            if path == "/api/paper/export":
                if not EXPORTS or set(b) - {"password", "code"} or "?" in self.path:
                    auth.audit("export_denied", user["email"], ip)
                    return self._json({"error":"Export unavailable or invalid request."}, 403)
                auth.require_recent_credentials(user, b.get("password",""), b.get("code",""), ip)
                result = privacy.paper_export(WORKSPACES.for_user(user).paper)
                if not auth.session(self._token()):
                    return self._json({"error":"Sign in again.", "signin":True}, 401)
                auth.audit("paper_export", user["email"], ip, f"rows={len(result['trades'])}")
                return self._json(result)
            if path == "/api/auth/logout":
                auth.logout(self._token(), ip)
                return self._json({"ok": True}, cookie=self._cookie(None))
            if path == "/api/auth/password":
                auth.change_password(user, b.get("old", ""), b.get("new", ""), ip, b.get("code", ""))
                return self._json({"ok": True, "note": "Password changed. Sign in again on every device."}, cookie=self._cookie(None))
            if path == "/api/auth/2fa/begin":
                auth.require_recent_credentials(user, b.get("password",""), "", ip, password_only=True)
                return self._json(auth.totp_begin(user, self._token()))
            if path == "/api/auth/2fa/enable":
                auth.totp_enable(user, self._token(), b.get("secret", ""), b.get("code", ""), ip)
                return self._json({"ok": True}, cookie=self._cookie(None))
            if path == "/api/auth/2fa/disable":
                if PUBLIC_ORIGIN and user["role"]=="admin":
                    raise auth.AuthError("Administrators must keep two-step sign-in enabled.")
                auth.totp_disable(user, b.get("password", ""), b.get("code",""), ip)
                return self._json({"ok": True}, cookie=self._cookie(None))
            if path == "/api/auth/invite":
                if PUBLIC_ORIGIN and b.get("role") == "admin":
                    raise auth.AuthError("Provision administrators locally before deployment.")
                tok = auth.create_invite(user, b.get("email", ""), b.get("role", "member"), ip)
                return self._json({"link": f"{self._base()}/accept#token={tok}", "expires_days": auth.INVITE_TTL // 86400})
            if path == "/api/auth/reset":
                tok = auth.create_reset(user, int(b.get("user_id", 0)), ip)
                return self._json({"link": f"{self._base()}/accept#token={tok}", "expires_hours": 24})
            if path == "/api/auth/revoke_invite":
                auth.revoke_invite(user, b.get("email", ""), ip)
                return self._json({"ok": True})
            if path == "/api/auth/disable":
                if "disabled" not in b:
                    raise auth.AuthError("Choose whether to disable the account.")
                if PUBLIC_ORIGIN and b.get("disabled") is False:
                    target = auth.user_by_id(b.get("user_id", 0))
                    if target and target["role"] == "admin" and not target["totp"]:
                        raise auth.AuthError("Enroll this administrator locally first.")
                auth.set_disabled(user, int(b.get("user_id", 0)), bool(b.get("disabled", True)), ip)
                return self._json({"ok": True})
            if path in ("/api/agents/run", "/api/agents/thesis", "/api/paper/auto", "/api/paper/check", "/api/paper/acknowledge"):
                desk = WORKSPACES.for_user(user)
            if path == "/api/agents/run":
                asset = b.get("asset", "crypto")
                if asset not in INTERVALS:
                    return self._json({"error": "Unknown asset class."}, 400)
                token, uid = self._token(), user["id"]
                def authorized():
                    current = auth.session(token)
                    return current is not None and current[0]["id"] == uid
                started = desk.run_async(guard=authorized, asset=asset, size="all" if b.get("size") == "all" else "popular")
                return self._json({"started": started, "note": None if started else "The desk is already running."})
            if path == "/api/agents/thesis":
                try:
                    price = float(b.get("price", ""))
                except (TypeError, ValueError):
                    return self._json({"error": "Enter a price."}, 400)
                try:
                    if b.get("action") == "open":
                        return self._json(desk.memory.open(str(b.get("id", "")), price, float(b.get("qty") or 0)))
                    if b.get("action") == "close":
                        return self._json(desk.memory.close(str(b.get("id", "")), price))
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
                return self._json({"error": "action must be open or close"}, 400)
            if path == "/api/paper/acknowledge":
                at = b.get("scheduled_at")
                if not JOBS or type(at) is not int or at % 60 or not (0 <= at < 10**12):
                    return self._json({"error": "Choose a blocked scheduled scan."}, 400)
                if not JOBS.acknowledge(desk.owner_key, at // 60):
                    return self._json({"error": "Scan is no longer awaiting review."}, 409)
                return self._json({"acknowledged": True})
            if path == "/api/paper/auto":
                if not isinstance(b.get("on"), bool):
                    return self._json({"error": "Use true or false for auto entry."}, 400)
                desk.paper.set_setting("auto", b["on"])
                auth.audit("paper_auto_changed", user["email"], ip, "on" if b["on"] else "off")
                return self._json({"auto": desk.paper.setting("auto", False)})
            if path == "/api/paper/check":
                closed = desk.paper.check()
                return self._json({"closed": len(closed)})
            return self._json({"error": "not found"}, 404)
        except BusyError as e:
            return self._json({"error": str(e)}, 503)
        except auth.NeedCode as e:
            return self._json({"error": str(e), "need_code": True}, 401)
        except auth.AuthError as e:
            return self._json({"error": str(e)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:
            return self._internal_error(e)

    def _base(self) -> str:
        if PUBLIC_ORIGIN:
            return PUBLIC_ORIGIN
        proto = "http"
        return f"{proto}://{self.headers.get('Host', 'localhost')}"


def warm_up():
    """Pre-compute popular markets in the background so clicks are near-instant.
    World-economy data builds on its own thread so it never delays a market."""
    for fn in (macro_snapshot, crypto_regime):
        threading.Thread(target=lambda f=fn: _try(f), daemon=True).start()
    time.sleep(8)  # let the user's first request go first
    jobs = [(s, "crypto") for s in D.CRYPTO_SYMBOLS[:5]] + [(s, "stock") for s in D.STOCK_SYMBOLS[:5]]
    for sym, asset in jobs:
        try:
            analyze(sym, asset, "1d", 1)
        except Exception as e:
            print(f"warm-up {sym}: {type(e).__name__}")


WORKSPACES = Workspaces()
JOBS = None
PAPER_SCHEDULER = os.environ.get("QUANT_PAPER_AUTOSTART", "0") == "1"


def agent_rules() -> dict:
    from engine.agents.config import load
    return load()


def _each_desk(label, action):
    """Keep a failing account from interrupting other accounts or leaking their data."""
    try:
        for desk in WORKSPACES.active():
            try:
                action(desk)
            except Exception as exc:
                print(f"{label} failed: {type(exc).__name__}", flush=True)
    except Exception as exc:
        print(f"Workspace scan failed: {type(exc).__name__}", flush=True)


def _check_alerts(desk):
    desk.rung.extend(desk.agents["alerts"].check())
    del desk.rung[:-20]


def alerts_loop():
    time.sleep(30)
    while True:
        _each_desk("alerts", _check_alerts)
        time.sleep(60)


def _scan_paper(desk):
    if not desk.paper.setting("auto", False):
        return
    every = max(15, agent_rules()["paper_every_minutes"]) * 60
    for asset in ("crypto", "stock"):
        if asset == "stock" and not paper_mod.market_open():
            continue
        previous = desk.paper.setting("scan_at_" + asset, 0)
        if time.time() - previous >= every:
            if desk.run_now(asset=asset, size="popular"):
                if desk.state["error"]:
                    raise RuntimeError("Incomplete full scan")
                completed = time.time()
                desk.paper.set_setting("scan_at_" + asset, completed)
                desk.paper.set_setting("last_run", {"asset": asset, "at": completed})
        else:
            if desk.run_fast(asset) is not None and desk.state["error"]:
                raise RuntimeError("Incomplete fast scan")


def paper_loop():
    """Run opted-in simulated entries separately from open position management."""
    time.sleep(15)
    while True:
        _each_desk("paper scheduling", lambda desk: JOBS.schedule(desk.owner_key)
                   if desk.paper.setting("auto", False) else None)
        time.sleep(60)


def process_scan(queue, registry):
    job = queue.claim()
    if not job:
        return False
    key = job[0]
    if not queue.start(job):
        return True
    result = "review"
    try:
        if key not in auth.active_desk_keys():
            raise paper_jobs.Cancelled()
        desk = registry._open(key)

        def authorized():
            return (queue.valid(job) and key in auth.active_desk_keys()
                    and desk.paper.setting("auto", False))

        with paper_jobs.permission(authorized):
            _scan_paper(desk)
        result = "done"
    except paper_jobs.Cancelled:
        result = "cancelled"
    finally:
        queue.finish(job, result)
    return True


def scan_worker():
    while True:
        try:
            if process_scan(JOBS, WORKSPACES):
                continue
        except Exception as exc:
            print(f"Paper worker error: {type(exc).__name__}", flush=True)
        time.sleep(2)


def paper_management_loop():
    while True:
        _each_desk("paper management", lambda desk: desk.paper.check())
        time.sleep(10)


def equity_loop():
    """Persist actual marks. Missed buckets stay missing."""
    while True:
        _each_desk("paper equity", lambda desk: desk.paper.mark_equity())
        interval = max(10, agent_rules()['equity_mark_seconds'])
        time.sleep(max(1, interval - time.time() % interval))


def resolver_loop():
    """Every 20 minutes, check every due prediction in the journal against what the market did."""
    # Historical grades are immutable on startup. Explicit audited migrations only.
    time.sleep(60)
    while True:
        try:
            n = journal.resolve_due()
            if n:
                print(f"journal: resolved {n} predictions")
        except Exception as e:
            print(f"journal resolver: {type(e).__name__}")
        time.sleep(1200)


def _try(fn):
    try:
        fn()
    except Exception as e:
        print(f"warm-up {fn.__name__}: {type(e).__name__}")


if __name__ == "__main__":
    os.umask(0o077)
    if PUBLIC_ORIGIN:
        auth.check_deployment()
    container = os.environ.get("QUANT_CONTAINER") == "1"
    if container and not auth.has_users():
        sys.exit("Create an administrator with scripts/admin.py create before starting the container.")
    port = int(os.environ.get("PORT", 8000))
    try:
        srv = ThreadingHTTPServer(("0.0.0.0" if container else "127.0.0.1", port), Handler)
    except OSError as e:
        if e.errno in (errno.EADDRINUSE, 48, 98):
            print(f"\nPort {port} is already in use - an older server is probably still running.\n"
                  f"Stop it, then start this one again:\n\n    lsof -ti tcp:{port} | xargs kill\n    python3 server.py\n")
            sys.exit(1)
        raise
    print(f"Quant AI Terminal -> http://localhost:{port}" + ("   [SYNTHETIC DEMO DATA]" if D.DEMO else ""))
    setup = None if container else auth.new_setup_token()
    if setup:
        # Only someone who can see this terminal can claim the app: that is the trust anchor.
        print(f"\nNo admin account yet. Create it with this one-time link (valid {auth.SETUP_TTL // 60} minutes):\n"
              f"\n    http://localhost:{port}/setup#token={setup}\n\n"
              "Copy the whole link, including the part after #. Each restart makes a new link.\n"
              "Or, in a second terminal in this folder:  python3 scripts/admin.py create\n"
              "After that, only the admin can invite people.\n", flush=True)
    if not D.DEMO and os.environ.get('QUANT_STREAMS', '1') == '1':
        HUB.start()
    threading.Thread(target=warm_up, daemon=True).start()
    markets.start_scanner()
    if not container and not PUBLIC_ORIGIN:
        threading.Thread(target=code_watcher, daemon=True).start()
    threading.Thread(target=alerts_loop, daemon=True).start()
    threading.Thread(target=resolver_loop, daemon=True).start()
    if PAPER_SCHEDULER:
        JOBS = paper_jobs.ScanQueue(state_path("scheduler.db"))
        threading.Thread(target=scan_worker, daemon=True).start()
        threading.Thread(target=paper_management_loop, daemon=True).start()
        threading.Thread(target=equity_loop, daemon=True).start()
        threading.Thread(target=paper_loop, daemon=True).start()
    srv.serve_forever()
