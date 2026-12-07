"""The build receipt binds a checkout to what a deploy built; verify never builds."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess

import fleet_release as release  # noqa: E402
import pytest

SHA = 'a' * 40


def make_release(root):
    stage = root / 'releases' / SHA
    binaries = {'fleetctl': b'#!/bin/sh\nexit 2\n'}
    for name, body in binaries.items():
        path = stage / release.LAUNCH_BINARIES[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        path.chmod(0o755)
    return stage


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


def make_checkout(root):
    repo = root / 'checkout'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    (repo / 'tracked').write_text('original')
    subprocess.run(['git', '-C', str(repo), 'add', 'tracked'], check=True)
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@example.org',
                    'commit', '-qm', 'fixture'], check=True)
    return repo


def test_build_names_the_features_and_every_launch_binary_digest(tmp_path):
    stage = make_release(tmp_path)
    receipt = release.build(stage, SHA, 'camera-node', ['rerun'], ['fleetctl'])
    assert receipt['schema'] == 'tatbot.receipt/1' and receipt['kind'] == 'build'
    assert receipt['source_sha'] == SHA and receipt['release'] == str(stage)
    assert receipt['features'] == ['rerun']
    assert set(receipt['binaries']) == set(release.LAUNCH_BINARIES)
    for name, record in receipt['binaries'].items():
        path = stage / release.LAUNCH_BINARIES[name]
        assert record['path'] == str(path)
        assert record['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    # A named binary the build did not produce fails the build, not a launch.
    empty = tmp_path / 'viewer' / 'releases' / SHA
    empty.mkdir(parents=True)
    with pytest.raises(ValueError, match='launch binary missing'):
        release.build(empty, SHA, 'viewer', [], ['fleetctl'])
    with pytest.raises(ValueError, match='not a launch binary'):
        release.build(stage, SHA, 'camera-node', [], ['unknown-bin'])
    with pytest.raises(ValueError, match='release root must be absolute'):
        release.build(stage.relative_to(tmp_path), SHA, 'camera-node', [], ['fleetctl'])


def test_release_root_in_receipt_is_absolute(tmp_path):
    stage = make_release(tmp_path)
    receipt = release.build(stage, SHA, 'arm-node', [], ['fleetctl'])
    path = stage / release.RECEIPT
    receipt['release'] = 'relative/release'
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='invalid build receipt'):
        release.load(path)


def test_checkout_switches_to_a_relocated_build_only_with_its_new_receipt(tmp_path):
    checkout = make_checkout(tmp_path)
    source_sha = git(checkout, 'rev-parse', 'HEAD')
    old = make_release(tmp_path / 'old')
    moved = make_release(tmp_path / 'moved')
    old_receipt = release.build(old, source_sha, 'arm-node', [], list(release.LAUNCH_BINARIES))
    new_receipt = release.build(moved, source_sha, 'arm-node', [], list(release.LAUNCH_BINARIES))
    stamp = checkout / release.STAMP
    stamp.write_text(json.dumps(old_receipt))
    assert release.verify(checkout)['release'] == str(old)
    stamp.write_text(json.dumps(new_receipt))
    assert release.verify(checkout)['release'] == str(moved)
    stamp.write_text(json.dumps(old_receipt))
    (old / 'bin/fleetctl').unlink()
    with pytest.raises(ValueError, match='launch binary missing'):
        release.verify(checkout)


def test_verify_binds_each_launch_path_to_the_receipt_release(tmp_path):
    stage = make_release(tmp_path)
    checkout = make_checkout(tmp_path)
    receipt = release.build(stage, git(checkout, 'rev-parse', 'HEAD'), 'camera-node', [],
                            list(release.LAUNCH_BINARIES))
    receipt['binaries']['fleetctl']['path'] = str(stage / 'other/fleetctl')
    (checkout / release.STAMP).write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='launch binary path differs: fleetctl'):
        release.verify(checkout)


def test_build_and_verify_refuse_a_launch_parent_symlink_outside_release(tmp_path):
    stage = make_release(tmp_path)
    checkout = make_checkout(tmp_path)
    receipt = release.build(stage, git(checkout, 'rev-parse', 'HEAD'), 'arm-node', [],
                            ['fleetctl'])
    (checkout / release.STAMP).write_text(json.dumps(receipt))
    outside = tmp_path / 'outside-bin'
    shutil.move(str(stage / 'bin'), outside)
    (stage / 'bin').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='component path escapes release'):
        release.build(stage, SHA, 'arm-node', [], ['fleetctl'])
    with pytest.raises(ValueError, match='component path escapes release'):
        release.verify(checkout)


@pytest.fixture
def service_build(tmp_path):
    stage = make_release(tmp_path)
    component = stage / 'bin/tatbot-visiond'
    component.write_bytes(b'#!/bin/sh\nexit 5\n')
    component.chmod(0o755)
    source = stage / 'source'
    source.mkdir()
    (source / 'tracked').write_text('same archived source\n')
    manifest = {'schema': 'tatbot.receipt/1', 'kind': 'source-manifest',
                'source_sha': SHA, 'archive_sha256': 'f' * 64,
                'files': {'tracked': {'kind': 'file', 'executable': False,
                                      'sha256': hashlib.sha256((source / 'tracked').read_bytes()).hexdigest()}}}
    manifest_bytes = json.dumps(manifest).encode()
    (stage / 'source-manifest.json').write_bytes(manifest_bytes)
    (stage / 'build.sha').write_text(SHA)
    (stage / release.INCOMPLETE).touch()
    release.main(['build', '--stage', str(stage), '--sha', SHA, '--node', 'camera-node',
                  '--binary', 'fleetctl', '--component', 'bin/tatbot-visiond'])
    assert not (stage / release.INCOMPLETE).exists()
    return stage, manifest_bytes


def test_complete_staged_service_build_is_reusable_only_while_every_binding_matches(service_build, tmp_path):
    stage, manifest_bytes = service_build
    source = stage / 'source'
    component = stage / 'bin/tatbot-visiond'
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    def expected():
        return release.reusable(stage, SHA, 'camera-node', [],
                                ['fleetctl'],
                                ['bin/tatbot-visiond'], manifest_digest)
    assert expected()['components']['bin/tatbot-visiond'] == hashlib.sha256(component.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='component set differs'):
        release.reusable(stage, SHA, 'camera-node', [], ['fleetctl'], [], manifest_digest)
    (stage / release.INCOMPLETE).touch()
    with pytest.raises(ValueError, match='did not finish'):
        expected()
    with pytest.raises(ValueError, match='did not finish'):
        release.verify(source)
    (stage / release.INCOMPLETE).unlink()
    component.write_bytes(b'changed service executable')
    with pytest.raises(ValueError, match='component changed'):
        expected()
    with pytest.raises(ValueError, match='component changed'):
        release.verify(source)
    component.write_bytes(b'#!/bin/sh\nexit 5\n')
    (stage / 'bin/fleetctl').write_bytes(b'changed launch executable')
    with pytest.raises(ValueError, match='launch binary changed'):
        expected()
    (stage / 'bin/fleetctl').write_bytes(b'#!/bin/sh\nexit 2\n')
    (source / 'tracked').write_text('changed source')
    with pytest.raises(ValueError, match='release source changed'):
        expected()
    (source / 'tracked').write_text('same archived source\n')
    (stage / 'source-manifest.json').write_bytes(manifest_bytes + b' ')
    with pytest.raises(ValueError, match='source manifest differs'):
        expected()
    (stage / 'source-manifest.json').write_bytes(manifest_bytes)
    outside = tmp_path / 'other-fleetctl'
    outside.write_bytes((stage / 'bin/fleetctl').read_bytes())
    receipt_path = stage / release.RECEIPT
    receipt = json.loads(receipt_path.read_text())
    receipt['binaries']['fleetctl']['path'] = str(outside)
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='launch binary path differs'):
        expected()


def test_legacy_tree_receipt_verifies_but_only_empty_trees_match_the_service_build(service_build):
    stage, manifest_bytes = service_build
    path = stage / release.RECEIPT
    receipt = json.loads(path.read_bytes())
    reuse_args = (stage, SHA, 'camera-node', [], ['fleetctl'], ['bin/tatbot-visiond'],
                 hashlib.sha256(manifest_bytes).hexdigest())
    receipt.update(generated_trees={}, python_toolchains={})
    path.write_text(json.dumps(receipt))
    assert release.reusable(*reuse_args) == receipt

    record = {'sha256': 'b' * 64, 'entries': 1, 'file_bytes': 12}
    receipt['generated_trees']['runtime'] = record
    receipt['python_toolchains']['runtime'] = {**record, 'path': str(stage / 'python')}
    path.write_text(json.dumps(receipt))
    assert release.verify(stage / 'source') == receipt
    with pytest.raises(ValueError, match='component set differs'):
        release.reusable(*reuse_args)


@pytest.mark.parametrize('fields', [
    {'generated_trees': []},
    {'python_toolchains': None},
    {'generated_trees': {'runtime': {}}},
    {'python_toolchains': {'runtime': {'path': '/python', 'sha256': 'b' * 64, 'entries': 1, 'file_bytes': 0}}},
])
def test_verify_refuses_malformed_legacy_tree_fields(service_build, fields):
    stage, _ = service_build
    path = stage / release.RECEIPT
    receipt = json.loads(path.read_bytes())
    path.write_text(json.dumps({**receipt, **fields}))
    with pytest.raises(ValueError, match='invalid'):
        release.verify(stage / 'source')


def test_component_receipt_rejects_path_escape_and_missing_artifact(tmp_path):
    stage = make_release(tmp_path)
    with pytest.raises(ValueError, match='component missing'):
        release.build(stage, SHA, 'camera-node', [], ['fleetctl'], ['bin/absent'])
    with pytest.raises(ValueError, match='invalid component path'):
        release.build(stage, SHA, 'camera-node', [], ['fleetctl'], ['../outside'])
    escaped = stage / 'escaped'
    escaped.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match='component path escapes release'):
        release.build(stage, SHA, 'camera-node', [], ['fleetctl'], ['escaped/outside'])


def test_component_receipt_hashes_a_venv_interpreter_leaf_symlink(tmp_path):
    stage = make_release(tmp_path)
    external_python = tmp_path / 'python-runtime'
    external_python.write_bytes(b'python v1')
    external_python.chmod(0o755)
    venv = stage / 'source/python/tatbot_sim2/.venv/bin'
    venv.mkdir(parents=True)
    (venv / 'python').symlink_to(external_python)
    relative = 'source/python/tatbot_sim2/.venv/bin/python'
    receipt = release.build(stage, SHA, 'arm-node', [], ['fleetctl'], [relative])
    assert receipt['components'][relative] == hashlib.sha256(b'python v1').hexdigest()
    (stage / release.RECEIPT).write_text(json.dumps(receipt))
    source = stage / 'source'
    (source / 'tracked').write_text('source')
    manifest = {'schema': 'tatbot.receipt/1', 'kind': 'source-manifest', 'source_sha': SHA,
                'archive_sha256': 'f' * 64,
                'files': {'tracked': {'kind': 'file', 'executable': False,
                                      'sha256': hashlib.sha256(b'source').hexdigest()}}}
    manifest_bytes = json.dumps(manifest).encode()
    (stage / 'source-manifest.json').write_bytes(manifest_bytes)
    (stage / 'build.sha').write_text(SHA)
    def reusable():
        return release.reusable(stage, SHA, 'arm-node', [], ['fleetctl'], [relative],
                                hashlib.sha256(manifest_bytes).hexdigest())
    assert reusable() == receipt
    external_python.write_bytes(b'python v2')
    with pytest.raises(ValueError, match='component changed'):
        reusable()


def test_the_cli_writes_the_receipt_beside_the_stage_and_verify_reads_it_back(tmp_path, capsys):
    stage = make_release(tmp_path)
    release.main(['build', '--stage', str(stage), '--sha', SHA, '--node', 'camera-node',
                  '--features', 'zenoh,rerun', '--binary', 'fleetctl'])
    written = json.loads((stage / 'build.json').read_text())
    assert written['features'] == ['rerun', 'zenoh']
    assert capsys.readouterr().out.strip() == str(stage / 'build.json')
    repo = make_checkout(tmp_path)
    written['source_sha'] = git(repo, 'rev-parse', 'HEAD')
    (repo / '.tatbot-build.json').write_text(json.dumps(written))
    release.main(['verify', '--checkout', str(repo), '--binary', 'fleetctl'])
    assert capsys.readouterr().out.strip() == str(stage / 'bin/fleetctl')
    release.main(['verify', '--checkout', str(repo)])
    assert json.loads(capsys.readouterr().out)['release'] == str(stage)
    # A caller that needs a build feature names it; a receipt without it refuses.
    release.main(['verify', '--checkout', str(repo), '--binary', 'fleetctl',
                  '--feature', 'zenoh', '--feature', 'rerun'])
    assert capsys.readouterr().out.strip() == str(stage / 'bin/fleetctl')
    with pytest.raises(SystemExit) as refused:
        release.main(['verify', '--checkout', str(repo), '--binary', 'fleetctl', '--feature', 'realsense'])
    assert refused.value.code == 3
    assert 'built without realsense' in capsys.readouterr().err


@pytest.mark.parametrize('moved', ['head', 'edits', 'binary', 'release', 'unstamped'])
def test_verify_refuses_a_checkout_that_moved_past_its_receipt(tmp_path, moved, capsys):
    stage = make_release(tmp_path)
    repo = make_checkout(tmp_path)
    receipt = release.build(stage, git(repo, 'rev-parse', 'HEAD'), 'arm-node', ['zenoh', 'rerun'],
                            list(release.LAUNCH_BINARIES))
    (repo / '.tatbot-build.json').write_text(json.dumps(receipt))
    assert release.verify(repo) == receipt
    if moved == 'head':
        (repo / 'tracked').write_text('later')
        subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@example.org',
                        'commit', '-qam', 'later'], check=True)
        expected = 'checkout is at'
    elif moved == 'edits':
        (repo / 'tracked').write_text('edited')
        expected = 'tracked edits'
    elif moved == 'binary':
        (stage / 'bin/fleetctl').write_bytes(b'#!/bin/sh\nexit 9\n')
        expected = 'changed since its build'
    elif moved == 'release':
        (stage / 'bin/fleetctl').unlink()
        expected = 'launch binary missing'
    else:
        (repo / '.tatbot-build.json').unlink()
        expected = 'no build receipt'
    with pytest.raises(ValueError, match=expected):
        release.verify(repo)
    with pytest.raises(SystemExit) as refused:
        release.main(['verify', '--checkout', str(repo), '--binary', 'fleetctl'])
    assert refused.value.code == 3
    assert expected in capsys.readouterr().err
    assert capsys.readouterr().out == ''


def test_verify_never_runs_cmake_or_cargo(tmp_path, monkeypatch):
    stage = make_release(tmp_path)
    repo = make_checkout(tmp_path)
    receipt = release.build(stage, git(repo, 'rev-parse', 'HEAD'), 'arm-node', ['zenoh'],
                            list(release.LAUNCH_BINARIES))
    (repo / '.tatbot-build.json').write_text(json.dumps(receipt))
    seen = []
    real = subprocess.Popen

    class Recorded(real):
        def __init__(self, argv, *args, **kwargs):
            seen.append(argv[0])
            super().__init__(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, 'Popen', Recorded)
    release.verify(repo)
    assert set(seen) == {'git'}
    # A release's own source tree verifies its archive instead of asking git.
    source = stage / 'source'
    (source / 'scripts').mkdir(parents=True, exist_ok=True)
    (source / 'scripts/x').write_text('x')
    (stage / 'build.json').write_text(json.dumps(receipt))
    seen.clear()
    monkeypatch.setattr(release, 'verify_archive', lambda checkout, expected: expected)
    assert release.verify(source) == receipt
    assert seen == []


def test_gitless_viewer_overlay_verifies_only_manifested_source(tmp_path):
    stage = make_release(tmp_path)
    source = stage / 'source'
    checkout = tmp_path / 'viewer'
    relative = 'scripts/lib/tatbot_digest.py'
    for root in (source, checkout):
        (root / 'scripts/lib').mkdir(parents=True)
        (root / relative).write_text('same archived source\n')
    manifest = {'schema': 'tatbot.receipt/1', 'kind': 'source-manifest',
                'source_sha': SHA, 'archive_sha256': 'f' * 64,
                'files': {relative: {'kind': 'file', 'executable': False,
                                     'sha256': hashlib.sha256((source / relative).read_bytes()).hexdigest()}}}
    (stage / 'source-manifest.json').write_text(json.dumps(manifest))
    receipt = release.build(stage, SHA, 'viewer', [], ['fleetctl'])
    (checkout / '.tatbot-build.json').write_text(json.dumps(receipt))
    (checkout / '.tatbot-deploy.json').write_text(json.dumps({'source_commit': SHA}))
    (checkout / 'scripts/lib/__pycache__').mkdir()
    (checkout / 'scripts/lib/__pycache__/tatbot_digest.pyc').write_bytes(b'generated here')
    assert release.verify(checkout) == receipt
    (checkout / relative).write_text('local tracked edit\n')
    with pytest.raises(ValueError, match='release source changed'):
        release.verify(checkout)
    (checkout / relative).write_text('same archived source\n')
    (checkout / '.tatbot-deploy.json').write_text(json.dumps({'source_commit': 'b' * 40}))
    with pytest.raises(ValueError, match='viewer overlay source differs'):
        release.verify(checkout)
