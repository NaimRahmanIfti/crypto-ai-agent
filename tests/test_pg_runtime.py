"""Use only the ephemeral cluster created by scripts/test_full.py."""
import os
from pathlib import Path
import subprocess
import pytest
from engine import auth, data
from engine.agents import config
from engine.agents.workspaces import Workspaces
from engine.agents.pg_paper import verify_role, connect, close_pool


@pytest.mark.skipif(not os.getenv('QUANT_RUNTIME_DRILL'), reason='Use scripts/test_full.py')
def test_paper_runtime_recovery(tmp_path, monkeypatch):
    import psycopg
    from psycopg.conninfo import make_conninfo
    admin = os.environ['QUANT_TEST_PG_DSN']
    bin_dir = Path(os.environ['PG_BIN'])
    with psycopg.connect(admin, autocommit=True) as db:
        db.execute('CREATE ROLE quant_app LOGIN NOSUPERUSER NOBYPASSRLS')
        for name in ('pilot','recovery'):
            db.execute('CREATE DATABASE ' + name)

    def run(tool, db, *args):
        subprocess.run([bin_dir/tool, '--dbname', make_conninfo(admin, dbname=db), *args], check=True)

    def grant(db):
        run('psql', db, '-X', '-1', '-v', 'ON_ERROR_STOP=1', '-v', 'runtime_role=quant_app',
            '-f', 'migrations/pg/002_runtime_grants.sql')

    run('psql', 'pilot', '-X', '-1', '-v', 'ON_ERROR_STOP=1', '-f', 'migrations/pg/001_private_paper.sql')
    grant('pilot')
    with psycopg.connect(make_conninfo(admin, dbname='pilot')) as db:
        with pytest.raises(RuntimeError):
            verify_role(db)
    monkeypatch.setenv('QUANT_PG_POOL_SIZE', '1')
    secret = tmp_path/'dsn'
    secret.write_text(make_conninfo(admin, dbname='pilot', user='quant_app'))
    secret.chmod(0o600)
    monkeypatch.setenv('QUANT_PAPER_DSN_FILE', str(secret))
    monkeypatch.setenv('AUTH_DB', str(tmp_path/'auth.db'))
    monkeypatch.setattr(config, 'STATE', str(tmp_path))
    monkeypatch.setattr(auth, '_conn', None)
    monkeypatch.setattr(auth, '_conn_path', None)
    monkeypatch.setattr(data, 'DEMO', False)
    pw = 'Disposable recovery test password 4!'
    owner = auth.create_admin_local('admin@example.test', 'Test', pw)
    try:
        user = auth.accept_invite(auth.create_invite(owner,'member@example.test'), 'Member', pw)
        desks = Workspaces()
        a, b = [desks.for_user(u).paper for u in (owner,user)]
        for p, symbol, gain in [(a,'BTC',10),(b,'ETH',-20)]:
            p.set_setting('auto', True)
            p.set_setting('symbol', symbol)
            row = dict(id='same', book='account', status='PENDING', created=1, symbol=symbol)
            p._save(row)
            assert p._rows("id=? AND status IN ('OPEN','PENDING')", ('same',))
            p._save(dict(row, status='CLOSED', closed=2, pnl=gain))
            p.mark_equity(120)
            p.entry_limits()
        from engine.privacy import paper_export
        assert [t['symbol'] for t in paper_export(a)['trades']] == ['BTC']
        assert [t['symbol'] for t in paper_export(b)['trades']] == ['ETH']
        assert a.balance() - b.balance() == 30
        assert a._all_marks() != b._all_marks()
        with pytest.raises(psycopg.errors.InsufficientPrivilege), a.transaction() as db:
            db.execute('INSERT INTO private_paper.settings VALUES (%s,\'test\',\'true\')', (b.key,))
        # The same physical connection must forget tenant context after rollback and commit.
        with connect() as db:
            pid = db.info.backend_pid
            assert db.execute('SELECT * FROM private_paper.trades').fetchall() == []
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=6) as pool:
            assert list(pool.map(lambda p: p.setting('symbol'), [a,b]*20)) == ['BTC','ETH']*20
        with connect() as db:
            assert db.info.backend_pid == pid
            assert db.execute('SELECT * FROM private_paper.trades').fetchall() == []
        dump = tmp_path/'backup.dump'
        run('pg_dump','pilot','-Fc','--schema=private_paper','--no-acl','--no-owner','-f',dump)
        run('pg_restore','recovery','--exit-on-error','--single-transaction','--no-owner','--no-privileges',dump)
        with psycopg.connect(make_conninfo(admin, dbname='recovery')) as db:
            db.execute("""UPDATE private_paper.settings SET value='false' WHERE key='auto'""")
        grant('recovery')
        secret.write_text(make_conninfo(admin, dbname='recovery', user='quant_app'))
        for u, symbol in ((owner,'BTC'), (user,'ETH')):
            p = Workspaces().for_user(u).paper
            assert [r['symbol'] for r in p._rows()] == [symbol]
            assert p.setting('symbol') == symbol and p.setting('auto') is False
            assert len(p._all_marks()) == 1
        secret.write_text('')
        with pytest.raises(ValueError):
            a.balance()
        monkeypatch.delenv('QUANT_PAPER_DSN_FILE')
        with pytest.raises(RuntimeError, match='Missing PostgreSQL'):
            Workspaces().for_user(owner)
    finally:
        close_pool()
        auth._conn.close()
