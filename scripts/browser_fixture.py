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
                      QUANT_CACHE_DIR=folder+'/cache', QUANT_FORWARD_DIR=folder+'/forward', AUTH_DB=folder+'/auth.db')
    from engine import auth
    from server import Handler, ThreadingHTTPServer
    admin = auth.create_admin_local('audit@example.test', 'UI audit', 'Temporary browser test 2026!')
    import server as app
    from engine.paper_jobs import ScanQueue
    app.PAPER_SCHEDULER = False
    app.JOBS = ScanQueue(folder + "/fixture-queue.db")
    app.JOBS.schedule(auth.desk_key(admin["id"]))
    job = app.JOBS.claim()
    app.JOBS.start(job)
    app.JOBS.finish(job, "review")
    server = ThreadingHTTPServer(('127.0.0.1', int(os.environ.get('PORT',8765))), Handler)
    print('FIXTURE_READY', server.server_port, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
