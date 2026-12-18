"""Single-process pilot. No implicit access to the legacy shared ledger."""
from functools import lru_cache, partial
import os
import re
import threading

from .config import state_path
from .orchestrator import Desk
from .. import auth


class Workspaces:
    def __init__(self):
        self._desks = {}
        self._lock = threading.Lock()

    def _open(self, key):
        if not re.fullmatch(r"[0-9a-f]{32}", key):
            raise ValueError("Invalid workspace key")
        root = state_path("accounts", key)
        with self._lock:
            if root not in self._desks:
                os.makedirs(root, mode=0o700, exist_ok=True)
                storage = lru_cache(maxsize=32)(partial(state_path, "accounts", key))
                paper = None
                if "QUANT_PAPER_DSN_FILE" in os.environ:
                    from .pg_paper import PostgresPaper
                    paper = PostgresPaper(key, auth.workspace_user_id(key), storage=storage)
                elif os.path.lexists(storage("postgres.active")):
                    raise RuntimeError("Missing PostgreSQL configuration for this workspace")
                desk = Desk(storage=storage, paper=paper)
                desk.owner_key = key
                self._desks[root] = desk
            return self._desks[root]

    def for_user(self, user):
        return self._open(auth.desk_key(user["id"]))

    def active(self):
        for key in auth.active_desk_keys():
            yield self._open(key)
