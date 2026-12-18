"""Request and deployment boundaries for the private research service."""
import os
import re
import stat
from urllib.parse import urlsplit


def origin(value, *, host=False):
    """Canonicalize a single explicit HTTP(S) origin. No userinfo or paths."""
    if not value or not re.fullmatch(r'[a-zA-Z0-9.\[\]:/-]+', value) or value.endswith(':'):
        return None
    try:
        parsed = urlsplit('//' + value if host else value)
        if (not parsed.hostname or parsed.path or parsed.query or parsed.fragment or
                (not host and parsed.scheme not in ('https','http')) or parsed.port == 0):
            return None
        return parsed.hostname, parsed.port
    except ValueError:
        return None


def deployment_origin(env):
    """Refuse non-local deployment with the default desktop settings."""
    hosts = {h.strip().lower() for h in env.get('ALLOWED_HOSTS','localhost').split(',')}
    public = env.get('QUANT_PUBLIC_ORIGIN','')
    if not public and hosts <= {'localhost','127.0.0.1','::1'}:
        return ''
    from scripts.pilot_preflight import valid_hosts
    if (not public.startswith('https://') or not origin(public)
            or not valid_hosts(public[8:]) or hosts != {public[8:].lower()}
            or env.get('SECURE_COOKIES') != '1' or env.get('QUANT_PAPER_AUTOSTART','0') != '0'
            or env.get('QUANT_DEMO','0') != '0'):
        raise ValueError('External hosts require one matching HTTPS origin, secure cookies, demo and scheduler off.')
    return public.lower()


def verify_private_file(path):
    info = os.lstat(path)
    if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077
            or info.st_uid != os.geteuid() or info.st_nlink != 1):
        raise ValueError('Expected a private owner-only credential file')


EXPORT_FIELDS = ('id','symbol','asset','side','timeframe','book','status','created',
                 'opened','closed','fill','exit','qty','stop','target','cost','pnl','r')


def paper_export(paper):
    rows = paper._rows()
    return {'schema': 1, 'mode': 'paper_only',
            'trades': [{key: row.get(key) for key in EXPORT_FIELDS} for row in rows]}


def authenticator_key():
    from cryptography.fernet import Fernet
    path = os.environ.get("QUANT_MFA_KEY_FILE")
    if not path:
        raise RuntimeError("Provide QUANT_MFA_KEY_FILE before opening encrypted accounts.")
    verify_private_file(path)
    with open(path, "rb") as key:
        return Fernet(key.read(128).strip())


def protect_seed(uid, seed):
    if "QUANT_MFA_KEY_FILE" not in os.environ and not os.getenv("QUANT_PUBLIC_ORIGIN"):
        return seed  # compatibility for local-only installations
    return "enc1:" + authenticator_key().encrypt(f"{uid}:{seed}".encode()).decode()


def read_seed(uid, stored):
    if not stored.startswith("enc1:"):
        if os.getenv("QUANT_PUBLIC_ORIGIN"):
            raise RuntimeError("Seal existing authenticator secrets offline before startup.")
        return stored
    owner, seed = authenticator_key().decrypt(stored[5:].encode()).decode().split(":",1)
    if owner != str(uid):
        raise ValueError("Authenticator owner mismatch")
    return seed
