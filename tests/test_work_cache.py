from concurrent.futures import ThreadPoolExecutor
from threading import Event
import pytest
from engine.work_cache import WorkCache, BusyError

def test_bounds_expiry_and_failures():
    c=WorkCache(capacity=2)
    assert c.run('a',10,lambda:1)==1
    assert c.run('a',10,lambda:2)==1
    assert c.run('a',0,lambda:2)==2
    c.run('b',10,lambda:3); c.run('c',10,lambda:4)
    assert c.status()['cached']==2
    with pytest.raises(ValueError): c.run('bad',10,lambda: int('bad'))
    assert c.status()['active']==0
    assert c.run('bad',10,lambda:5)==5

def test_concurrent_work_is_shared_and_overload_rejected():
    c=WorkCache(workers=1); entered=Event(); release=Event()
    def work():
        entered.set(); release.wait(5); return 42
    with ThreadPoolExecutor(3) as pool:
        first=pool.submit(c.run,'a',10,work)
        assert entered.wait(2)
        second=pool.submit(c.run,'a',10,lambda:99)
        with pytest.raises(BusyError): c.run('b',10,lambda:0)
        release.set()
        assert first.result()==second.result()==42
    assert c.status()['completed']==1
