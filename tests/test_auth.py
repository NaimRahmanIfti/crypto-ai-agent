"""Invite-only access: nobody gets in without an admin's invite.

Feeds raw HTTP requests through the server's real request handler (no network port
needed) against a throwaway auth database.
"""

import http.client
import io
import json
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server  # noqa: E402
from engine import auth  # noqa: E402

ADMIN = ("boss@example.com", "correct horse battery staple")
MEMBER = ("ana@example.com", "a long and quiet river 42")


class _Conn:
    """Stands in for a socket: reads come from `data`, writes go to `out`."""

    def __init__(self, data, out):
        self.data, self.out = data, out

    def makefile(self, mode, *a, **k):
        return io.BytesIO(self.data) if "r" in mode else self.out

    def sendall(self, b):
        self.out.write(b)


class Client:
    """A tiny browser: keeps the session cookie and the CSRF token."""

    def __init__(self, port):
        self.port, self.cookie, self.csrf = port, None, None

    def req(self, method, path, body=None, headers=None, host=None):
        h = {"Host": host or f"localhost:{self.port}"}
        if self.cookie:
            h["Cookie"] = f"{server.COOKIE}={self.cookie}"
        data = b""
        if body is not None:
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        h["Content-Length"] = str(len(data))
        h.update(headers or {})
        wire = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in h.items()) + "\r\n"
        out = io.BytesIO()
        server.Handler(_Conn(wire.encode() + data, out), ("127.0.0.1", 50000), None)   # the real handler, no socket
        r = http.client.HTTPResponse(_Conn(out.getvalue(), None), method=method)
        r.begin()
        raw = r.read()
        for k, v in r.getheaders():
            if k.lower() == "set-cookie" and v.startswith(server.COOKIE + "="):
                val = v.split(";", 1)[0].split("=", 1)[1]
                self.cookie = val or None
        try:
            js = json.loads(raw)
        except ValueError:
            js = None
        return r.status, js, dict(r.getheaders())

    def get(self, path, **kw):
        return self.req("GET", path, **kw)

    def post(self, path, body=None, csrf=True, **kw):
        hdr = kw.pop("headers", {}) or {}
        if csrf and self.csrf:
            hdr["X-CSRF-Token"] = self.csrf
        return self.req("POST", path, body or {}, headers=hdr, **kw)

    def login(self, email, pw, code=""):
        st, js, _ = self.post("/api/auth/login", {"email": email, "password": pw, "code": code}, csrf=False)
        if st == 200:
            self.csrf = self.get("/api/auth/me")[1]["csrf"]
        return st, js


class AuthServer(unittest.TestCase):
    port = 8000

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["AUTH_DB"] = os.path.join(self.tmp.name, "auth.db")
        auth._conn = None
        auth._ip_fails.clear()

    def tearDown(self):
        if auth._conn:
            auth._conn.close()
        auth._conn = None
        os.environ.pop("AUTH_DB", None)
        self.tmp.cleanup()

    # ---------------------------------------------------------------- helpers
    def client(self):
        return Client(self.port)

    def admin(self):
        tok = auth.new_setup_token()
        c = self.client()
        st, js, _ = c.post("/api/auth/setup", {"token": tok, "email": ADMIN[0], "name": "Boss", "password": ADMIN[1]}, csrf=False)
        self.assertEqual(st, 200, js)
        c.csrf = c.get("/api/auth/me")[1]["csrf"]
        return c

    def invite(self, admin, email=MEMBER[0], role="member"):
        st, js, _ = admin.post("/api/auth/invite", {"email": email, "role": role})
        self.assertEqual(st, 200, js)
        return js["link"].split("#token=")[1]

    def member(self, admin):
        tok = self.invite(admin)
        m = self.client()
        st, js, _ = m.post("/api/auth/accept", {"token": tok, "name": "Ana", "password": MEMBER[1]}, csrf=False)
        self.assertEqual(st, 200, js)
        m.csrf = m.get("/api/auth/me")[1]["csrf"]
        return m

    # ---------------------------------------------------------------- strangers
    def test_paper_accounts_are_private_and_persistent(self):
        from unittest.mock import patch
        from engine.agents import config
        from engine.agents.workspaces import Workspaces
        from engine.agents.paper import PaperAgent

        with patch.object(config, "STATE", self.tmp.name), patch.object(server, "WORKSPACES", Workspaces()):
            legacy = PaperAgent()
            legacy.set_setting("last_run", {"private": "legacy"})
            a = self.admin()
            b = self.member(a)
            owner = a.get("/api/auth/me")[1]["user"]
            member = b.get("/api/auth/me")[1]["user"]
            first = server.WORKSPACES.for_user(owner)
            second = server.WORKSPACES.for_user(member)
            first.paper.set_setting("last_run", {"private": "first"})
            first.paper._save(dict(id="private-order", status="PENDING", symbol="BTC",
                                   asset="crypto", book="account", setup="trend", timeframe="1h",
                                   side="LONG", created=time.time(), planned_risk=20, qty=1, entry_plan=100))
            first.memory._save([{"id": "secret", "status": "IDEA", "symbol": "BTC"}])
            first.state["last"] = {"private": "first"}
            first.rung.append({"symbol": "private"})
            for agent in ("alerts", "broker", "memory"):
                self.assertNotEqual(first.agents[agent].path, second.agents[agent].path)
            self.assertEqual(a.post("/api/paper/auto", {"on": True})[0], 200)
            self.assertEqual(b.post("/api/paper/auto", {"on": "false"})[0], 400)
            self.assertEqual(b.post("/api/paper/auto", {"on": False, "user_id": owner["id"]})[0], 200)
            self.assertEqual(b.post("/api/agents/thesis", {"action":"open", "id":"secret", "price":1, "qty":1})[0], 400)
            self.assertEqual(first.memory.all()[0]["status"], "IDEA")
            data = b.get("/api/agents")[1]
            self.assertEqual(data["rung"], [])
            self.assertIsNone(data["result"])
            server.WORKSPACES = Workspaces()
            data = b.get("/api/paper?user_id=" + str(owner["id"]))[1]
            self.assertFalse(data["auto"])
            self.assertIsNone(data["last_run"])
            self.assertIn("scheduler_enabled", data)
            self.assertEqual(data["open"], [])
            self.assertEqual(a.get("/api/paper")[1]["open"][0]["id"], "private-order")
            with patch.object(server.paper_mod, "market_open", return_value=False), patch.object(
                first, "run_now", return_value=True
            ) as run, patch.object(second, "run_now") as skip:
                server._scan_paper(first)
                server._scan_paper(second)
                run.assert_called_once_with(asset="crypto", size="popular")
                skip.assert_not_called()
            first.paper.set_setting("last_run", {"private":"first"})
            self.assertTrue(a.get("/api/paper")[1]["auto"])
            self.assertEqual(a.get("/api/paper")[1]["last_run"], {"private":"first"})
            self.assertEqual(legacy.setting("last_run"), {"private":"legacy"})
            auth.set_disabled(owner, member["id"], True, "127.0.0.1")
            self.assertEqual(b.get("/api/paper")[0], 401)
            self.assertEqual(list(server.WORKSPACES.active()), [server.WORKSPACES.for_user(owner)])

    def test_concurrent_desk_creation(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch
        from engine.agents import config
        from engine.agents.workspaces import Workspaces

        user = self.admin().get("/api/auth/me")[1]["user"]
        with patch.object(config, "STATE", self.tmp.name), ThreadPoolExecutor(6) as pool:
            registry = Workspaces()
            results = list(pool.map(registry.for_user, [user] * 20))
            self.assertEqual(len({id(d) for d in results}), 1)
            self.assertFalse(results[0].paper.stats()["auto"])
            with self.assertRaises(ValueError):
                registry._open("../legacy")

    def test_shared_market_snapshot_under_concurrent_readers(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from unittest.mock import patch
        from engine.work_cache import WorkCache

        owner = self.admin()
        member = self.member(owner)
        readers = 50
        start = Barrier(readers, timeout=15)
        def read(i):
            c = self.client()
            c.cookie = (member if i % 2 else owner).cookie
            start.wait()
            return c.get("/api/mtf?symbol=BTC&asset=crypto")[:2]

        def compute(symbol, asset):
            time.sleep(.1)
            return {"symbol": symbol, "asset": asset}

        with patch.object(server, "_mtf_work", WorkCache()), patch.object(
            server, "mtf_matrix", side_effect=compute
        ) as provider, ThreadPoolExecutor(readers) as pool:
            results = list(pool.map(read, range(readers)))
            self.assertEqual(results, [(200, {"symbol":"BTC", "asset":"crypto"})] * readers)
            provider.assert_called_once_with("BTC", "crypto")
            counts = server._mtf_work.status()
            self.assertEqual(counts["hits"] + counts["shared"], readers - 1)
            self.assertEqual(member.get("/api/mtf?symbol=BTC&asset=stock")[1]["asset"], "stock")
            self.assertEqual(provider.call_count, 2)

    def test_stranger_gets_nothing(self):
        self.admin()
        s = self.client()
        st, js, _ = s.get("/api/universe")
        self.assertEqual(st, 401)
        self.assertTrue(js["signin"])
        st, _, h = s.get("/")
        self.assertEqual(st, 302)
        self.assertEqual(h["Location"], "/login")
        self.assertEqual(s.get("/app.js")[0], 302)          # the app code itself is private
        self.assertEqual(s.get("/auth.js")[0], 200)         # only the sign-in page is public
        self.assertEqual(s.get("/../server.py")[0], 302)

    def test_no_public_sign_up(self):
        self.admin()
        s = self.client()
        st, _, _ = s.post("/api/auth/accept", {"token": "made-up", "name": "x", "password": "some long password 1"}, csrf=False)
        self.assertEqual(st, 400)
        st, _, _ = s.post("/api/auth/setup", {"token": "x", "email": "e@example.com", "password": "some long password 1"}, csrf=False)
        self.assertEqual(st, 400)
        self.assertEqual(s.login("e@example.com", "some long password 1")[0], 400)

    def test_fresh_install_redirects_to_setup_and_token_is_single_use(self):
        s = self.client()
        st, _, h = s.get("/")
        self.assertEqual((st, h["Location"]), (302, "/setup"))
        tok = auth.new_setup_token()
        st, _, _ = s.post("/api/auth/setup", {"token": tok, "email": ADMIN[0], "password": ADMIN[1]}, csrf=False)
        self.assertEqual(st, 200)
        t = self.client()
        st, _, _ = t.post("/api/auth/setup", {"token": tok, "email": "evil@example.com", "password": "another long password"}, csrf=False)
        self.assertEqual(st, 400)
        self.assertIsNone(auth.new_setup_token())          # no new setup link once an admin exists

    # ---------------------------------------------------------------- invites
    def test_invite_flow(self):
        a = self.admin()
        m = self.member(a)
        st, js, _ = m.get("/api/auth/me")
        self.assertEqual((st, js["user"]["email"], js["user"]["role"]), (200, MEMBER[0], "member"))
        self.assertEqual(m.get("/api/universe")[0], 200)
        # and a fresh browser can sign in with the chosen password
        self.assertEqual(self.client().login(*MEMBER)[0], 200)

    def test_invite_is_single_use_revocable_and_expires(self):
        a = self.admin()
        tok = self.invite(a)
        self.assertEqual(self.client().post("/api/auth/accept", {"token": tok, "password": MEMBER[1]}, csrf=False)[0], 200)
        self.assertEqual(self.client().post("/api/auth/accept", {"token": tok, "password": "different long pass 9"}, csrf=False)[0], 400)

        tok2 = self.invite(a, "bo@example.com")
        self.assertEqual(a.post("/api/auth/revoke_invite", {"email": "bo@example.com"})[0], 200)
        self.assertFalse(self.client().post("/api/auth/invite_info", {"token":tok2})[1]["valid"])
        self.assertEqual(self.client().post("/api/auth/accept", {"token": tok2, "password": MEMBER[1]}, csrf=False)[0], 400)

        tok3 = self.invite(a, "cy@example.com")
        auth._db().execute("UPDATE invites SET expires=? WHERE email=?", (time.time() - 1, "cy@example.com"))
        auth._db().commit()
        self.assertEqual(self.client().post("/api/auth/accept", {"token": tok3, "password": MEMBER[1]}, csrf=False)[0], 400)

    def test_weak_password_refused(self):
        a = self.admin()
        tok = self.invite(a)
        st, js, _ = self.client().post("/api/auth/accept", {"token": tok, "password": "short"}, csrf=False)
        self.assertEqual(st, 400)
        self.assertIsNotNone(auth.invite_info(tok))         # a failed attempt doesn't burn the invite

    # ---------------------------------------------------------------- roles
    def test_member_cannot_do_admin_things(self):
        a = self.admin()
        m = self.member(a)
        self.assertEqual(m.post("/api/auth/invite", {"email": "x@example.com"})[0], 400)
        self.assertEqual(m.get("/api/auth/people")[0], 403)
        self.assertEqual(m.get("/api/auth/audit")[0], 403)
        self.assertEqual(m.post("/api/auth/disable", {"user_id": 1})[0], 400)
        self.assertEqual(m.post("/api/auth/reset", {"user_id": 1})[0], 400)

    def test_disable_kicks_user_out(self):
        a = self.admin()
        m = self.member(a)
        uid = m.get("/api/auth/me")[1]["user"]["id"]
        self.assertEqual(a.post("/api/auth/disable", {"user_id": uid, "disabled": True})[0], 200)
        self.assertEqual(m.get("/api/universe")[0], 401)
        self.assertEqual(self.client().login(*MEMBER)[0], 400)
        self.assertEqual(a.post("/api/auth/disable", {"user_id": 1, "disabled": True})[0], 400)  # not yourself

    # ---------------------------------------------------------------- sessions & CSRF
    def test_csrf_token_required(self):
        a = self.admin()
        st, _, _ = a.post("/api/auth/invite", {"email": "x@example.com"}, csrf=False)
        self.assertEqual(st, 403)
        st, _, _ = a.post("/api/auth/invite", {"email": "x@example.com"}, csrf=False, headers={"X-CSRF-Token": "guess"})
        self.assertEqual(st, 403)

    def test_cross_site_and_unknown_host_refused(self):
        a = self.admin()
        self.assertEqual(a.post("/api/auth/invite", {"email": "x@example.com"}, headers={"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(a.get("/api/universe", host="evil.example")[0], 421)    # DNS rebinding

    def test_cookie_is_httponly_and_strict(self):
        tok = auth.new_setup_token()
        c = self.client()
        _, _, h = c.post("/api/auth/setup", {"token": tok, "email": ADMIN[0], "password": ADMIN[1]}, csrf=False)
        self.assertIn("HttpOnly", h["Set-Cookie"])
        self.assertIn("SameSite=Strict", h["Set-Cookie"])
        self.assertIn("frame-ancestors 'none'", h["Content-Security-Policy"])
        self.assertEqual(h["X-Frame-Options"], "DENY")

    def test_logout_and_expiry(self):
        a = self.admin()
        old = a.cookie
        self.assertEqual(a.post("/api/auth/logout")[0], 200)
        a.cookie = old                                     # a stolen copy of the cookie is dead too
        self.assertEqual(a.get("/api/universe")[0], 401)

        b = self.client()
        b.login(*ADMIN)
        auth._db().execute("UPDATE sessions SET last_seen=?", (time.time() - auth.SESSION_IDLE - 5,))
        auth._db().commit()
        self.assertEqual(b.get("/api/universe")[0], 401)

    def test_lockout_after_repeated_failures(self):
        self.admin()
        s = self.client()
        for _ in range(auth.MAX_FAILS):
            self.assertEqual(s.login(ADMIN[0], "wrong password here")[0], 400)
        st, js = s.login(*ADMIN)                           # right password, still locked
        self.assertEqual(st, 400)
        self.assertIn("locked", js["error"])

    def test_same_error_for_unknown_user_and_wrong_password(self):
        self.admin()
        e1 = self.client().login("nobody@example.com", "whatever long pass")[1]["error"]
        e2 = self.client().login(ADMIN[0], "whatever long pass")[1]["error"]
        self.assertEqual(e1, e2)

    def test_reset_link_signs_out_everywhere(self):
        a = self.admin()
        m = self.member(a)
        uid = m.get("/api/auth/me")[1]["user"]["id"]
        st, js, _ = a.post("/api/auth/reset", {"user_id": uid})
        tok = js["link"].split("#token=")[1]
        self.assertEqual(self.client().post("/api/auth/accept", {"token": tok, "password": "brand new long phrase 7"}, csrf=False)[0], 200)
        self.assertEqual(m.get("/api/universe")[0], 401)
        self.assertEqual(self.client().login(*MEMBER)[0], 400)
        self.assertEqual(self.client().login(MEMBER[0], "brand new long phrase 7")[0], 200)

    # ---------------------------------------------------------------- two-factor
    def test_export_is_private_minimal_and_audited(self):
        from unittest.mock import patch
        from engine.agents import config
        from engine.agents.workspaces import Workspaces
        with patch.object(config, 'STATE', self.tmp.name), patch.object(server,'WORKSPACES',Workspaces()):
            a = self.admin()
            m = self.member(a)
            url = '/api/paper/export'
            with patch.object(server,'EXPORTS',False):
                self.assertEqual(m.post(url)[0],403)
            with patch.object(server,'EXPORTS',True):
                self.assertEqual(self.client().post(url)[0],401)
                self.assertEqual(m.post(url, csrf=False)[0],403)
                self.assertEqual(m.post(url, {'user_id':1})[0],403)
                self.assertEqual(m.post(url, {'password':'wrong'})[0],400)
                for client, account, sym in ((a, ADMIN, 'BTC'), (m, MEMBER, 'ETH')):
                    u = auth.user_by_email(account[0])
                    desk = server.WORKSPACES.for_user(u)
                    desk.paper._save(dict(id='same',symbol=sym,book='account',created=1,
                                          note='private-note',plan={'internal':True}))
                for client, account, sym in ((a, ADMIN, 'BTC'), (m, MEMBER, 'ETH')):
                    st, js, hdr = client.post(url, {'password':account[1]})
                    self.assertEqual(st,200,js)
                    self.assertEqual(hdr['Cache-Control'],'no-store')
                    self.assertEqual([r['symbol'] for r in js['trades']], [sym])
                    self.assertFalse({'note','plan','reasons','owner_key'} & js['trades'][0].keys())
                events = a.get('/api/auth/audit')[1]['events']
                self.assertEqual(sum(e['event']=='paper_export' for e in events),2)
                for secret in (a.cookie,m.csrf,MEMBER[1],ADMIN[1],'private-note'):
                    self.assertNotIn(secret,json.dumps(events))
                for url in ('/api/auth/audit','/api/health','/api/performance'):
                    self.assertEqual(m.get(url)[0],403)
                for desk in server.WORKSPACES.active():
                    desk.paper._conn.close()

    def test_session_bound_enrollment_and_replay(self):
        a = self.admin()
        other = self.client()
        self.assertEqual(other.login(*ADMIN)[0],200)
        self.assertEqual(a.post('/api/auth/2fa/begin')[0],400)
        setup = a.post('/api/auth/2fa/begin',{'password':ADMIN[1]})[1]
        code = auth.totp_code(setup['secret'])
        data = dict(secret=setup['secret'],code=code)
        self.assertEqual(other.post('/api/auth/2fa/enable', data)[0],400)
        self.assertEqual(a.post('/api/auth/2fa/enable', data)[0],200)
        self.assertEqual(other.get('/api/auth/me')[0],401)
        self.assertEqual(a.get('/api/auth/me')[0],401)
        self.assertEqual(a.login(*ADMIN,code=code)[0],200)
        self.assertEqual(other.login(*ADMIN,code=code)[0],400)
        self.assertEqual(a.post('/api/auth/2fa/disable',{'password':ADMIN[1]})[0],400)
        from unittest.mock import patch
        from pathlib import Path
        from cryptography.fernet import Fernet, InvalidToken
        from scripts.protect_mfa import seal
        key = Path(self.tmp.name)/'test.key'
        saved = Fernet.generate_key()
        key.write_bytes(saved)
        key.chmod(0o600)
        with patch.dict(os.environ, {'QUANT_MFA_KEY_FILE': str(key)}):
            with self.assertRaises(RuntimeError):
                auth.check_deployment()
            self.assertEqual(seal(Path(auth.db_path())),1)
            self.assertEqual(seal(Path(auth.db_path())),0)
            self.assertNotIn(setup['secret'],auth.user_by_email(ADMIN[0])['totp'])
            key.write_bytes(Fernet.generate_key())
            with self.assertRaises(InvalidToken):
                auth.check_deployment()
            key.write_bytes(saved)
            auth.check_deployment()
            with patch('engine.auth.time.time',return_value=time.time()+60):
                self.assertEqual(a.login(*ADMIN,code=auth.totp_code(setup['secret']))[0],200)
            auth.check_deployment()
        self.assertEqual(a.get('/api/auth/me')[0],401)

    def test_origin_and_private_logging(self):
        from unittest.mock import patch
        import contextlib
        a = self.admin()
        token = self.invite(a)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            self.assertEqual(self.client().post('/api/auth/invite_info',{'token':token})[1]['email'], MEMBER[0])
            self.assertEqual(self.client().get('/api/auth/invite_info?token='+token)[0],405)
            with patch.object(server,'analyze',side_effect=RuntimeError(token)):
                st, data, _ = a.get('/api/analyze')
                self.assertEqual(st,500)
                self.assertNotIn(token,str(data))
        self.assertNotIn(token,buf.getvalue())
        self.assertEqual(a.req('HEAD','/app.js')[0],405)
        self.assertEqual(a.post('/api/auth/logout',headers={'Origin':'http://localhost:9000'})[0],403)
        with self.assertRaises(RuntimeError):
            auth.check_deployment()
        with patch.object(server,'PUBLIC_ORIGIN','https://pilot.example.org'):
            opts = dict(host='pilot.example.org',headers={'X-Forwarded-Proto':'https'})
            self.assertEqual(a.get('/api/auth/me',host='pilot.example.org')[0],421)
            self.assertEqual(a.post('/api/auth/logout',**opts)[0],403)
            opts['headers']['Origin']='https://pilot.example.org'
            st, _, headers = a.post('/api/auth/logout',**opts)
            self.assertEqual(st,200)
            self.assertIn('Secure',headers['Set-Cookie'])
            self.assertIn('Strict-Transport-Security',headers)

    def test_export_needs_fresh_second_factor(self):
        from unittest.mock import patch
        from engine.agents import config
        from engine.agents.workspaces import Workspaces
        a = self.admin()
        secret = a.post('/api/auth/2fa/begin', {'password':ADMIN[1]})[1]['secret']
        code = auth.totp_code(secret)
        self.assertEqual(a.post('/api/auth/2fa/enable',dict(secret=secret, code=code))[0],200)
        self.assertEqual(a.login(*ADMIN,code=code)[0],200)
        with patch.object(config,'STATE',self.tmp.name), patch.object(server,'WORKSPACES',Workspaces()), patch.object(server,'EXPORTS',True):
            self.assertEqual(a.post('/api/paper/export',dict(password=ADMIN[1]))[0],400)
            self.assertEqual(a.post('/api/paper/export',dict(password=ADMIN[1],code=code))[0],400)
            with patch('engine.auth.time.time',return_value=time.time()+60):
                fresh = auth.totp_code(secret)
                self.assertEqual(a.post('/api/paper/export',dict(password=ADMIN[1],code=fresh))[0],200)
                for desk in server.WORKSPACES.active():
                    desk.paper._conn.close()

    def test_step_limit_and_expired_enrollment(self):
        from unittest.mock import patch
        a = self.admin()
        secret = a.post('/api/auth/2fa/begin',{'password':ADMIN[1]})[1]['secret']
        with patch('engine.auth.time.time',return_value=time.time()+301):
            result = a.post('/api/auth/2fa/enable',dict(secret=secret,code=auth.totp_code(secret)))
            self.assertEqual(result[0],400)
        with patch.object(auth,'MAX_FAILS',1):
            status, msg, _ = a.post('/api/auth/2fa/begin',{'password':ADMIN[1]})
            self.assertEqual(status,400)
            self.assertIn('Too many',msg['error'])

    def test_credential_change_revokes_pending_reset(self):
        a = self.admin()
        m = self.member(a)
        uid = m.get('/api/auth/me')[1]['user']['id']
        reset = a.post('/api/auth/reset', {'user_id':uid})[1]['link'].split('#token=')[1]
        self.assertEqual(m.post('/api/auth/password', {'old':MEMBER[1], 'new':'a fresh test phrase 348'})[0],200)
        self.assertIsNone(auth.invite_info(reset))
        self.assertEqual(m.get('/api/auth/me')[0],401)

    def test_two_factor_login(self):
        a = self.admin()
        s = a.post("/api/auth/2fa/begin", {"password":ADMIN[1]})[1]
        self.assertEqual(a.post("/api/auth/2fa/enable", {"secret": s["secret"], "code": "000000"})[0], 400)
        self.assertEqual(a.post("/api/auth/2fa/enable", {"secret": s["secret"], "code": auth.totp_code(s["secret"])})[0], 200)
        c = self.client()
        st, js = c.login(*ADMIN)
        self.assertEqual(st, 401)
        self.assertTrue(js["need_code"])
        wrong = f"{(int(auth.totp_code(s['secret'])) + 500_000) % 1_000_000:06d}"
        self.assertEqual(c.login(*ADMIN, code=wrong)[0], 400)
        self.assertEqual(c.login(*ADMIN, code=auth.totp_code(s["secret"]))[0], 200)

    # ---------------------------------------------------------------- terminal commands
    def test_terminal_admin_create_only_once(self):
        auth.new_setup_token()
        auth.create_admin_local(ADMIN[0], "Boss", ADMIN[1])
        self.assertEqual(self.client().login(*ADMIN)[0], 200)
        with self.assertRaises(auth.AuthError):
            auth.create_admin_local("second@example.com", "", "another long password")
        self.assertIsNone(auth.new_setup_token())

    def test_terminal_reset_unlocks_and_signs_out(self):
        a = self.admin()
        for _ in range(auth.MAX_FAILS):
            self.client().login(ADMIN[0], "wrong password here")
        auth.set_password_local(ADMIN[0], "fresh start long phrase 3")
        self.assertEqual(a.get("/api/universe")[0], 401)
        self.assertEqual(self.client().login(ADMIN[0], "fresh start long phrase 3")[0], 200)

    def test_totp_matches_rfc6238_vector(self):
        import base64
        secret = base64.b32encode(b"12345678901234567890").decode().rstrip("=")
        self.assertEqual(auth.totp_code(secret, 59), "287082")


if __name__ == "__main__":
    unittest.main()
