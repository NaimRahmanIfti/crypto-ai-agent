"""Defensive contracts against disposable local fixtures only."""
import os

import pytest

from engine.privacy import deployment_origin, verify_private_file


def test_external_deployment_is_explicit():
    local = {'ALLOWED_HOSTS':'localhost'}
    assert deployment_origin(local) == ''
    env = dict(ALLOWED_HOSTS='pilot.example.org', QUANT_PUBLIC_ORIGIN='https://pilot.example.org',
               SECURE_COOKIES='1')
    assert deployment_origin(env) == env['QUANT_PUBLIC_ORIGIN']
    for key, value in [('ALLOWED_HOSTS','other.example.org'), ('QUANT_DEMO','1'),
                       ('QUANT_PUBLIC_ORIGIN',''), ('QUANT_PAPER_AUTOSTART','1'),
                       ('SECURE_COOKIES','0'), ('QUANT_PUBLIC_ORIGIN','http://pilot.example.org')]:
        with pytest.raises(ValueError):
            deployment_origin({**env, key:value})


def test_credential_file_permissions(tmp_path):
    f = tmp_path/'dsn'
    f.write_text('test')
    f.chmod(0o600)
    verify_private_file(f)
    f.chmod(0o644)
    with pytest.raises(ValueError):
        verify_private_file(f)
    f.chmod(0o600)
    link = tmp_path/'link'
    link.symlink_to(f)
    with pytest.raises(ValueError):
        verify_private_file(link)
    os.link(f,tmp_path/'copy')
    with pytest.raises(ValueError):
        verify_private_file(f)
