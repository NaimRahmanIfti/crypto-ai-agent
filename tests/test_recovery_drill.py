"""A complete portable recovery using the app's auth and paper storage code."""
from engine import auth, data
from engine.agents import config
from engine.agents.workspaces import Workspaces
from scripts import workspace_backup, migrate_paper_postgres


def test_private_state_roundtrip(tmp_path, monkeypatch):
    source = tmp_path / 'original'
    source.mkdir()
    target = tmp_path / 'restored'
    target.mkdir()
    snapshot = tmp_path / 'offline'
    monkeypatch.setattr(auth, '_conn', None)
    monkeypatch.setattr(auth, '_conn_path', None)
    monkeypatch.setattr(data, 'DEMO', True)

    def select(root):
        monkeypatch.setenv('AUTH_DB', str(root/'demo'/'auth.db'))
        monkeypatch.setattr(config, 'STATE', str(root))

    select(source)
    email, pw = 'owner@example.test', 'Fictional test-only recovery password 4!'
    owner = auth.create_admin_local(email, 'Test', pw)
    invite = auth.create_invite(owner, 'unused@example.test')
    token, user = auth.login(email, pw)
    desk = Workspaces().for_user(user)
    desk.paper.set_setting('auto', True)
    desk.paper._save(dict(id='fixture', created=1, symbol='BTC', status='PENDING'))
    desk.memory._save([{'id':'test-thesis'}])
    desk.paper._conn.close()
    auth._conn.close()
    auth._conn = None
    workspace_backup.backup(source/'demo', snapshot)
    workspace_backup.verify(snapshot)
    workspace_backup.restore(snapshot, target/'demo')
    assert migrate_paper_postgres.migrate(target/'demo')['trades'] == 1
    select(target)
    try:
        assert auth.session(token) is None
        assert auth.invite_info(invite) is None
        _, restored = auth.login(email, pw)
        recovered = Workspaces().for_user(restored)
        assert recovered.paper.setting('auto') is False
        assert recovered.paper._rows()[0]['id'] == 'fixture'
        assert recovered.memory.all() == [{'id':'test-thesis'}]
        recovered.paper._conn.close()
    finally:
        if auth._conn:
            auth._conn.close()


def test_split_volume_restore(tmp_path):
    import sqlite3
    from contextlib import closing
    paths = [tmp_path/name for name in ('state', 'forward', 'cache')]
    for root, name in zip(paths, ('auth.db', 'validation.db', 'journal.db')):
        root.mkdir()
        with closing(sqlite3.connect(root/name)) as db, db:
            db.execute("CREATE TABLE sessions (id text)")
            db.execute("INSERT INTO sessions VALUES (?)", (name,))
    archive = tmp_path/'archive'
    recovered = tmp_path/'recovered'
    workspace_backup.backup(paths[0], archive, forward=paths[1], cache=paths[2])
    workspace_backup.restore(archive, recovered)
    for name in ('auth.db', 'validation.db', 'journal.db'):
        with closing(sqlite3.connect(recovered/name)) as db:
            assert db.execute('SELECT * FROM sessions').fetchall() == (
                [] if name == 'auth.db' else [(name,)])
