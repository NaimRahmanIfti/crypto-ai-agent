"""Bounded live stream diagnostic using disposable state; no paper workers."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
with tempfile.TemporaryDirectory(prefix='quant-feed-probe-') as folder:
    os.environ['QUANT_STATE_DIR']=folder
    from engine.feeds import HUB
    HUB.start()
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        if HUB.quote('crypto','BTC'): break
        time.sleep(.5)
    print(json.dumps({'health':HUB.status(), 'btc':HUB.quote('crypto','BTC')},indent=2))
    HUB.stop()
