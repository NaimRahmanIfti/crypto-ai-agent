"""Run all tests with a private disposable PostgreSQL cluster. Fail on skips."""
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    sys.path.insert(0, os.getcwd())
    import psycopg
    import pytest

    class RequireAll:
        def pytest_sessionfinish(self, session, exitstatus):
            reporter = session.config.pluginmanager.get_plugin("terminalreporter")
            if not exitstatus and reporter.stats.get("skipped"):
                session.exitstatus = pytest.ExitCode.TESTS_FAILED

    pg = os.environ.get("PG_BIN")
    if not pg and shutil.which("initdb"):
        pg = Path(shutil.which("initdb")).parent
    if not pg and find_spec("pgserver"):
        pg = Path(find_spec("pgserver").origin).parent / "pginstall" / "bin"
    if not pg:
        raise SystemExit("Set PG_BIN to the directory containing initdb and pg_ctl.")
    with tempfile.TemporaryDirectory(prefix="quant-pg-", dir="/tmp") as folder:
        cluster = folder + "/db"
        subprocess.run([Path(pg)/"initdb", "-D", cluster, "--no-locale", "-E", "UTF8",
                        "--auth-local=trust", "--auth-host=reject"], check=True,
                       stdout=subprocess.DEVNULL)
        ctl = [Path(pg)/"pg_ctl", "-D", cluster, "-w"]
        subprocess.run(ctl + ["-o", f"-h '' -k {folder}", "-l", folder+"/log", "start"], check=True)
        try:
            os.environ["PG_BIN"] = str(pg)
            os.environ["QUANT_RUNTIME_DRILL"] = "1"
            os.environ["QUANT_TEST_PG_DSN"] = f"host={folder} dbname=postgres"
            with psycopg.connect(os.environ["QUANT_TEST_PG_DSN"]) as db:
                print("Disposable PostgreSQL", db.info.server_version, flush=True)
            return pytest.main(["-q", "-rs", "tests"], plugins=[RequireAll()])
        finally:
            subprocess.run(ctl + ["-m", "fast", "stop"], check=True)


if __name__ == "__main__":
    sys.exit(main())
