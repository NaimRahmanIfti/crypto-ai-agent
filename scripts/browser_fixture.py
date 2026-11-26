"""Isolated synthetic UI fixture. No real ledger, feeds, or background trading."""
import os
import sys
import tempfile
import threading
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
with tempfile.TemporaryDirectory(prefix='quant-browser-') as folder:
    os.environ.update(QUANT_DEMO='1', QUANT_STATE_DIR=folder+'/state',
                      QUANT_CACHE_DIR=folder+'/cache', AUTH_DB=folder+'/auth.db')
    from engine import auth
    from server import Handler, ThreadingHTTPServer
    auth.create_admin_local('audit@example.test', 'UI audit', 'Temporary browser test 2026!')
    server = ThreadingHTTPServer(('127.0.0.1', int(os.environ.get('PORT',8765))), Handler)
    print('FIXTURE_READY', flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
