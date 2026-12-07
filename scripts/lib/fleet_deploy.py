"""Deploy a pushed fleet source archive; never start or stop an arm process."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from fleet_install import checkout_of, select_services
from fleet_source import archive_manifest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/lib"))
from tatbot_paths import bootstrap  # noqa: E402

bootstrap()
from tatbot_cli import nodes as _nodes  # noqa: E402

# Deploy targets are ROLES, resolved through config/nodes.json, so no node name
# is frozen here and a clone describing a different fleet deploys to its own
# nodes: the fleet viewer and the overhead D555's owner.
DEPLOY_ROLES = ('rerun-server', 'overhead-depth')


def _role_node(role):
    """The single node carrying `role`, or None where the map does not say."""
    names = _nodes.nodes_with(_nodes.load(REPO), role)
    return names[0] if len(names) == 1 else None


DEPLOY_TARGETS = tuple(dict.fromkeys(
    n for n in (_role_node(r) for r in DEPLOY_ROLES) if n))
VIEWER_NODE = _role_node('rerun-server')


# A release build needs several GB. Nothing checked before, so a deploy would
# start a cargo build on a node at 99% and fill the rootfs of a live capture
# owner -- the deploy that needs the space being the one that cannot get it.
# The release tree and the build cache are measured separately because they
# are not always the same filesystem: a node may symlink ~/.cache onto a
# second disk, so a roomy build volume can hide a full system volume.
RELEASE_FREE_BYTES = 1 * 2**30
BUILD_FREE_BYTES = 5 * 2**30

FREE_PROBE = """import shutil, sys
from pathlib import Path
for path in sys.argv[1:]:
    where = Path(path)
    while not where.exists() and where != where.parent:
        where = where.parent
    print(shutil.disk_usage(where).free, where)
"""

# Verify and execute staged attester bytes with code supplied by this pushed
# deploy. Loading the two imports from verified bytes prevents a staged .pyc
# or an untracked module from shadowing even a genuine attester source file.
REUSE_HELPERS = ('scripts/lib/fleet_release.py', 'scripts/lib/fleet_source.py',
                 'scripts/lib/tatbot_digest.py')
TRUSTED_REUSE_RUNNER = """import hashlib, sys, types
from pathlib import Path
stage = Path(sys.argv[1])
source = stage / 'source'
if stage.is_symlink() or source.is_symlink():
    sys.exit(3)
names = ('scripts/lib/fleet_release.py', 'scripts/lib/fleet_source.py',
         'scripts/lib/tatbot_digest.py')
if tuple(sys.argv[3:9:2]) != names:
    sys.exit(3)
paths = [stage / 'source-manifest.json'] + [source / name for name in names]
digests = [sys.argv[2], *sys.argv[4:9:2]]
payloads = {}
for path, digest in zip(paths, digests, strict=True):
    if (path.is_symlink() or not path.is_file()
            or not path.parent.resolve().is_relative_to(source.resolve() if path != paths[0] else stage.resolve())):
        sys.exit(3)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        sys.exit(3)
    payloads[path] = data
if len(sys.argv) == 9:
    print('verified')
    sys.exit(0)
if sys.argv[9] != '--':
    sys.exit(3)
for module, path in (('tatbot_digest', paths[3]), ('fleet_source', paths[2])):
    loaded = types.ModuleType(module)
    loaded.__file__ = str(path)
    sys.modules[module] = loaded
    exec(compile(payloads[path], str(path), 'exec'), loaded.__dict__)
script = paths[1]
sys.argv = [str(script), *sys.argv[10:]]
exec(compile(payloads[script], str(script), 'exec'),
     {'__name__': '__main__', '__file__': str(script), '__package__': None})
"""


def _reuse_runner_argv(stage, manifest, manifest_digest, release_args=()):
    helpers = []
    for relative in REUSE_HELPERS:
        record = manifest['files'].get(relative)
        if not isinstance(record, dict) or record.get('kind') != 'file':
            raise ValueError(f'source archive lacks deploy verifier: {relative}')
        helpers.extend((relative, record['sha256']))
    return ['python3', '-I', '-S', '-c', TRUSTED_REUSE_RUNNER, stage, manifest_digest,
            *helpers, *(['--', *release_args] if release_args else [])]


def disk_shortfalls(measured, required):
    """Human-readable shortfalls; empty when every path has its headroom.

    Pure so the arithmetic is testable without a node: `measured` is
    (label, free_bytes, filesystem_path) and `required` the matching needs.
    """
    shortfalls = []
    for (label, free, where), need in zip(measured, required, strict=True):
        if free < need:
            shortfalls.append(
                f'{label}: {free // 2**20} MiB free on {where}, needs {need // 2**20} MiB')
    return shortfalls


def _ssh_command(target, command):
    if not isinstance(command, str):
        command = shlex.join(str(x) for x in command)
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', target, command]


def run(argv, **kwargs):
    print('+ ' + shlex.join(str(x) for x in argv), flush=True)
    return subprocess.run(argv, check=True, **kwargs)


def output(argv):
    return subprocess.check_output(argv, text=True).strip()


def remote(target, argv, **kwargs):
    return run(_ssh_command(target, argv), **kwargs)


def remote_output(target, argv):
    return output(_ssh_command(target, argv))


def preflight_disk(parser, target, release_path, build_path):
    """Refuse before staging rather than fail with a full disk mid-build."""
    rows = remote_output(target, ['python3', '-c', FREE_PROBE,
                                  release_path, build_path]).splitlines()
    if len(rows) != 2:
        parser.exit(5, f'deploy refused: could not measure disk on {target}\n')
    labels = ('release tree', 'build cache')
    measured = []
    for label, row in zip(labels, rows, strict=True):
        free, where = row.split(None, 1)
        measured.append((label, int(free), where))
    shortfalls = disk_shortfalls(measured, (RELEASE_FREE_BYTES, BUILD_FREE_BYTES))
    if shortfalls:
        parser.exit(5, 'deploy refused: not enough disk on the build node\n  '
                    + '\n  '.join(shortfalls) + '\n')


def arguments(parser):
    """Shared operator arguments; importing this module performs no deployment."""
    parser.add_argument('node', choices=('all', *DEPLOY_TARGETS))
    parser.add_argument('--service', action='append', default=[],
                        help='build and deploy only this exact manifested unit on one node; repeatable')
    parser.add_argument('--build-only', action='store_true',
                        help='stage and compile without installing system configuration or restarting services')


def stage_previous_viewer_source(parser, target, checkout, stage, baseline):
    """The viewer's currently deployed source goes beside the release so its
    build can diff against what it replaces. Only a tar-overlay viewer needs
    that: the install fast-forwards a git checkout (fleet_install.update_checkout),
    which has no overlay receipt to read on its first viewer deploy."""
    if subprocess.run(['ssh', '-o', 'BatchMode=yes', target, f'test -d {checkout}/.git']).returncode == 0:
        print(f'{target}: the viewer checkout is git, so no overlay baseline is staged', flush=True)
        return
    old = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', target,
        f"cat {checkout}/.tatbot-deploy.json"], text=True)
    previous_sha = json.loads(old)['source_commit']
    if len(previous_sha) != 40 or any(c not in '0123456789abcdef' for c in previous_sha):
        parser.exit(3, 'invalid previous viewer source receipt\n')
    with baseline.open('xb') as file:
        run(['git', 'archive', previous_sha], stdout=file)
    remote(target, ['mkdir', '-p', stage + '/previous-source'])
    with baseline.open('rb') as file:
        remote(target, ['tar', '-xf', '-', '-C', stage + '/previous-source'], stdin=file)
    remote(target, ['bash', '-c', 'printf %s ' + shlex.quote(previous_sha) + ' > ' + shlex.quote(stage + '/previous.sha')])


# The stencil observer's interpreter: a venv in the release, built from the
# observer's own requirements on the node that runs the observer service (the
# `track` role's node manifests it). The camera node has no simulator
# environment, and the observer must not inherit one.
OBSERVER_UNIT = 'tatbot-stencild.service'
CONSTELLATION_UNIT = 'tatbot-constellationd.service'
OBSERVER_UNITS = frozenset({OBSERVER_UNIT, CONSTELLATION_UNIT})
OBSERVER_REQUIREMENTS = 'scripts/vision/requirements-observer.txt'

# The body observer's interpreter: a second venv in the release, with the
# body model's runtime (a CUDA PyTorch), built only where posed is manifested.
POSE_UNIT = 'tatbot-posed.service'
POSE_REQUIREMENTS = 'scripts/vision/requirements-pose.txt'

# The head-pose observer's interpreter: a lightweight CPU venv (MediaPipe +
# OpenCV + NumPy), built only where headd is manifested.
HEAD_UNIT = 'tatbot-headd.service'
HEAD_REQUIREMENTS = 'scripts/vision/requirements-head.txt'

# These are the service branches of fleet_service.sh. A new unit needs an
# explicit dependency decision before a deploy may stage or switch it.
SERVICE_ENVIRONMENTS = {
    'tatbot-zenohd.service': (),
    'tatbot-zenoh-presence.service': (),
    'tatbot-visiond-d405.service': (),
    'tatbot-visiond-d555.service': (),
    'tatbot-trackd.service': (),
    OBSERVER_UNIT: ('observer-venv',),
    CONSTELLATION_UNIT: ('observer-venv',),
    POSE_UNIT: ('pose-venv',),
    HEAD_UNIT: ('head-venv',),
    'tatbot-cockpit.service': (),
}


def service_environments(services):
    units = {service['unit'] for service in services}
    unknown = units - SERVICE_ENVIRONMENTS.keys()
    if unknown:
        raise ValueError('unknown service runtime dependency: ' + ', '.join(sorted(unknown)))
    return sorted({environment for unit in units for environment in SERVICE_ENVIRONMENTS[unit]})


def observer_venv_steps(stage, services):
    """Shell lines that build the observer venv when the observer is selected."""
    if not any(service['unit'] in OBSERVER_UNITS for service in services):
        return []
    venv = stage + '/observer-venv'
    return [
        'command -v uv >/dev/null || { echo "observer staging requires uv" >&2; exit 5; }',
        shlex.join(['uv', 'venv', '--allow-existing', venv]),
        shlex.join(['uv', 'pip', 'install', '--python', venv + '/bin/python',
                    '-r', stage + '/source/' + OBSERVER_REQUIREMENTS]),
        shlex.join([venv + '/bin/python', '-c', 'import cv2, numpy']),
    ]


def pose_venv_steps(stage, services):
    """Shell lines that build the body observer's venv when posed is selected."""
    if not any(service['unit'] == POSE_UNIT for service in services):
        return []
    venv = stage + '/pose-venv'
    return [
        'command -v uv >/dev/null || { echo "pose staging requires uv" >&2; exit 5; }',
        shlex.join(['uv', 'venv', '--allow-existing', '--python', '3.12', venv]),
        shlex.join(['uv', 'pip', 'install', '--python', venv + '/bin/python',
                    '-r', stage + '/source/' + POSE_REQUIREMENTS]),
        shlex.join([venv + '/bin/python', '-c',
                    'import torch, gem.inference.pose; assert torch.cuda.is_available()']),
    ]


def head_venv_steps(stage, services):
    """Shell lines that build the head-pose observer's venv when headd is selected."""
    if not any(service['unit'] == HEAD_UNIT for service in services):
        return []
    venv = stage + '/head-venv'
    return [
        'command -v uv >/dev/null || { echo "head staging requires uv" >&2; exit 5; }',
        shlex.join(['uv', 'venv', '--allow-existing', '--python', '3.12', venv]),
        shlex.join(['uv', 'pip', 'install', '--python', venv + '/bin/python',
                    '-r', stage + '/source/' + HEAD_REQUIREMENTS]),
        shlex.join([venv + '/bin/python', '-c', 'import cv2, mediapipe, numpy']),
    ]


def component_plan(binaries, services, receipt):
    """The selected build closure reported beside the per-node reuse result.

    A full deploy (`receipt`) stages the bus controller the liveliness check
    runs.
    """
    service_envs = service_environments(services)
    units = {service['unit'] for service in services}
    return {
        'launch_binaries': ['fleetctl'] if receipt and 'fleetctl' in binaries else [],
        'service_units': [service['unit'] for service in services],
        'components': sorted({'bin/' + service['binary'] for service in services}
                             | ({'observer-venv/bin/python'} if units & OBSERVER_UNITS else set())
                             | ({'pose-venv/bin/python'} if POSE_UNIT in units else set())
                             | ({'head-venv/bin/python'} if HEAD_UNIT in units else set())),
        'environments': service_envs,
    }


def _plan_flags(plan):
    return [*(arg for name in plan['launch_binaries'] for arg in ('--binary', name)),
            *(arg for path in plan['components'] for arg in ('--component', path))]


def build_receipt_steps(stage, sha, node, binaries, services, *, receipt=True):
    """The remote build's last line: the receipt naming what was built.

    Every node's full deploy stages the bus controller. A binary the receipt
    must name and cannot find fails the build. A `--service` deploy writes no
    receipt.
    """
    plan = component_plan(binaries, services, receipt)
    if not plan['launch_binaries']:
        return []
    return [shlex.join(['python3', stage + '/source/scripts/lib/fleet_release.py', 'build',
                        '--stage', stage, '--sha', sha, '--node', node, *_plan_flags(plan)])]


def reusable_build(target, stage, sha, node_name, binaries, services, manifest):
    """Reuse only the complete Rust/service build with its exact source archive.

    Generated service environments remain outside the no-op path until their
    closure is explicitly bound.
    """
    if service_environments(services):
        return False
    plan = component_plan(binaries, services, True)
    if not plan['launch_binaries']:
        return False
    digest = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
    release_args = ['reusable', '--stage', stage, '--sha', sha, '--node', node_name,
                    '--manifest-sha256', digest, *_plan_flags(plan)]
    argv = _reuse_runner_argv(stage, manifest, digest, release_args)
    try:
        return remote_output(target, argv) == sha
    except subprocess.CalledProcessError:
        return False


def cargo_build_steps(binaries, services, stage):
    """Build each selected crate into the stage's bin/, plus zenohd when a service needs it."""
    build = []
    for binary, spec in binaries.items():
        command = ['cargo', 'build', '--locked', '--release', '-p', spec['package']]
        if spec['features']:
            command += ['--features', ','.join(spec['features'])]
        build += [shlex.join(command),
                  f'install -m 755 "$CARGO_TARGET_DIR/release/{binary}" {shlex.quote(stage + "/bin/" + binary + ".next")}',
                  shlex.join(["mv", "-f", stage + "/bin/" + binary + ".next", stage + "/bin/" + binary])]
    if any(s['binary'] == 'zenohd' for s in services):
        build += ['cargo install zenohd --version 1.10.0 --locked --no-default-features --features zenoh/transport_tcp,zenoh/auth_usrpwd --root ' + shlex.quote(stage)]
    return build


def _deploy_selection(parser, args):
    if args.service and args.node == 'all':
        parser.error('--service requires a specific node')
    os.chdir(Path(__file__).resolve().parents[2])
    run(['git', 'fetch', 'origin', 'main'])
    sha = output(['git', 'rev-parse', 'HEAD'])
    if sha != output(['git', 'rev-parse', 'origin/main']):
        parser.exit(3, 'deploy refused: HEAD must equal pushed origin/main\n')
    nodes = json.loads(output(['git', 'show', f'{sha}:config/nodes.json']))
    selected = DEPLOY_TARGETS if args.node == 'all' else (args.node,)
    try:
        for name in selected:
            service_environments(select_services(nodes[name]['services'], args.service))
    except (KeyError, ValueError) as error:
        parser.exit(3, f'deploy refused: {error}\n')
    return sha, nodes, selected


def _source_archive(run_dir, sha):
    archive = run_dir / 'source.tar'
    with archive.open('xb') as file:
        run(['git', 'archive', sha], stdout=file)
    manifest = archive_manifest(archive, sha)
    (run_dir / 'source-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    payload = json.dumps(manifest).encode()
    return archive, manifest, payload, hashlib.sha256(payload).hexdigest()


def _stage_context(parser, args, name, node, sha, digest):
    target = node['ssh']
    services = select_services(node['services'], args.service)
    user = target.split('@', 1)[0]
    stage = f'/home/{user}/.local/share/tatbot/releases/{sha}'
    # A full deploy stages the bus controller the liveliness check runs.
    binaries = {binary: {'package': binary, 'features': []}
                for binary in (() if args.service else ('fleetctl',))}
    for service in services:
        if service.get('package'):
            binaries[service['binary']] = service
    try:
        plan = {'staged_manifest_sha256': digest,
                **component_plan(binaries, services, not args.service)}
    except ValueError as error:
        parser.exit(3, f'deploy refused: {error}\n')
    return {'name': name, 'node': node, 'target': target, 'services': services, 'user': user,
            'stage': stage, 'binaries': binaries, 'plan': plan}


def _reuse_stage(args, context, sha, manifest):
    return not args.service and reusable_build(
        context['target'], context['stage'], sha, context['name'],
        context['binaries'], context['services'], manifest)


def _stage_previous_viewer(parser, args, context, run_dir):
    if context['name'] == VIEWER_NODE and not args.build_only:
        stage_previous_viewer_source(
            parser, context['target'], context['node'].get('checkout') or '~/tatbot',
            context['stage'], run_dir / f"previous-{context['name']}.tar")


def _transfer_source(context, archive, payload, sha):
    target, stage = context['target'], context['stage']
    remote(target, ['mkdir', '-p', stage + '/source', stage + '/bin'])
    remote(target, ['touch', stage + '/build.incomplete'])
    with archive.open('rb') as file:
        remote(target, ['tar', '-xf', '-', '-C', stage + '/source'], stdin=file)
    remote(target, ['python3', '-c',
                    'import pathlib,sys; p=pathlib.Path(sys.argv[1]); t=p.with_suffix(".next"); t.write_bytes(sys.stdin.buffer.read()); t.replace(p)',
                    stage + '/source-manifest.json'], input=payload)
    remote(target, ['python3', stage + '/source/scripts/lib/fleet_source.py',
                    '--repo', stage + '/source', '--verify-archive', '--expected', sha])


def _claim_fresh_stage(parser, target, stage):
    """Never extract over a complete or partial same-SHA release tree."""
    remote(target, ['mkdir', '-p', str(Path(stage).parent)])
    try:
        remote(target, ['mkdir', stage])
    except subprocess.CalledProcessError:
        parser.exit(3, f'deploy refused: {stage} already holds this sha and was not reused (a `--service` '
                       'deploy never reuses a stage); preserve it for inspection: select every unit this sha needs '
                       'in one command (`--service` repeats), or deploy a new sha\n')


def _build_commands(args, context, sha):
    stage, name = context['stage'], context['name']
    services, binaries = context['services'], context['binaries']
    build = ['set -eu', 'export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"',
             f'cd {shlex.quote(stage + "/source/rust")}',
             f'export TATBOT_SOURCE_COMMIT={shlex.quote(sha)}',
             f'export CARGO_TARGET_DIR="$HOME/.cache/tatbot-fleet-build/{name}"',
             'command -v cargo >/dev/null || { echo "missing cargo toolchain on build node" >&2; exit 5; }',
             shlex.join(['source', stage + '/source/scripts/lib/fleet_toolchain.sh']),
             shlex.join(['fleet_toolchain::use', stage + '/source']),
             'export CARGO_BUILD_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2 UV_CONCURRENT_BUILDS=2']
    build += cargo_build_steps(binaries, services, stage)
    build += observer_venv_steps(stage, services)
    build += pose_venv_steps(stage, services)
    build += head_venv_steps(stage, services)
    build += [shlex.join(['python3', stage + '/source/scripts/lib/fleet_source.py',
                           '--repo', stage + '/source', '--verify-archive', '--expected', sha]),
              'printf %s ' + shlex.quote(sha) + ' > ' + shlex.quote(stage + '/build.sha')]
    receipt = build_receipt_steps(stage, sha, name, binaries, services, receipt=not args.service)
    return build + (receipt or [shlex.join(['rm', stage + '/build.incomplete'])])


def _run_stage_build(args, context, sha):
    build = _build_commands(args, context, sha)
    remote(context['target'], ['bash', '-c', '\n'.join(build)])


def _stage_target(parser, args, name, node, sha, manifest, digest, run_dir, archive, payload):
    context = _stage_context(parser, args, name, node, sha, digest)
    target, stage = context['target'], context['stage']
    reused = _reuse_stage(args, context, sha, manifest)
    if reused:
        print(f'Reusing verified fleet build on {name}: {sha[:12]}')
        _stage_previous_viewer(parser, args, context, run_dir)
    else:
        preflight_disk(parser, target, stage,
                       f"/home/{context['user']}/.cache/tatbot-fleet-build/{name}")
        _claim_fresh_stage(parser, target, stage)
        _transfer_source(context, archive, payload, sha)
        _stage_previous_viewer(parser, args, context, run_dir)
        try:
            _run_stage_build(args, context, sha)
        except subprocess.CalledProcessError as error:
            return None, error.returncode
    row = {'node': name, 'target': target, 'stage': stage, 'sha': sha,
           'controller': stage + '/bin/fleetctl' if 'fleetctl' in context['binaries'] else None,
           'reused': reused, 'component_plan': context['plan']}
    return row, None


def _install_argv(row, sha, service_args, *, verify_only=False):
    return ['python3', row['stage'] + '/source/scripts/lib/fleet_install.py',
            '--stage', row['stage'], '--node', row['node'], '--sha', sha,
            *(['--verify-only'] if verify_only else ()), *service_args]


def _install_service_bundles(parser, args, stages, nodes, run_dir, sha):
    service_args = [arg for unit in args.service for arg in ('--service', unit)]
    for row in stages:
        remote(row['target'], _install_argv(row, sha, service_args, verify_only=True))
    if args.build_only:
        print('All selected builds completed; no checkout, unit or process changed.')
        return
    # Privilege is checked only after concrete binaries and units exist.
    for row in stages:
        remote(row['target'], ['sudo', '-n', 'true'])
    for row in stages:
        remote(row['target'], _install_argv(row, sha, service_args))
    verify_deployment(parser, stages, nodes, args.service, run_dir, sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    args = parser.parse_args()
    sha, nodes, selected = _deploy_selection(parser, args)
    run_dir = Path(os.environ['TATBOT_RUN_DIR'])
    archive, manifest, payload, digest = _source_archive(run_dir, sha)
    stages, build_errors = [], []
    # Build every selected target before installing any selected service.
    for name in selected:
        row, error = _stage_target(parser, args, name, nodes[name], sha, manifest,
                                   digest, run_dir, archive, payload)
        if error is not None:
            build_errors.append({'node': name, 'exit': error})
            continue
        stages.append(row)
        (run_dir / 'built.json').write_text(json.dumps(stages, indent=2) + '\n')
    if build_errors:
        (run_dir / 'build-errors.json').write_text(json.dumps(build_errors, indent=2) + '\n')
        print('Build failures recorded; no selected service installed', file=sys.stderr)
        sys.exit(1)
    _install_service_bundles(parser, args, stages, nodes, run_dir, sha)


def bus_controller(parser, stages, nodes):
    """The `fleetctl` the liveliness check runs, on the bus-router node.

    The controller comes from a build receipt: the
    stage this deploy built and installed on the router when it staged one
    there, else the release the router's checkout is stamped with (a
    `--service` deploy of another node builds no controller anywhere, and the
    stamp's release is protected from pruning). Nothing is compiled here.
    Returns the router's ssh target, its bus endpoint and the binary's path.
    """
    name, router = next((name, node) for name, node in nodes.items()
                        if isinstance(node, dict) and 'bus-router' in node.get('roles', []))
    target = router['ssh']
    endpoint = 'tcp/' + router['lan'] + ':7447'
    staged = next((row['controller'] for row in stages
                   if row['node'] == name and row.get('controller')), None)
    if staged:
        return target, endpoint, staged
    checkout = str(checkout_of(router, Path('/home') / target.split('@', 1)[0]))
    path = _verified_controller(target, checkout)
    if not path:
        # The checkout moves past its stamp (a daily merge, a CLI hop's pull) while the stamped
        # release, kept from pruning, still verifies against its own archived source.
        try:
            release = remote_output(target, ['python3', '-c', 'import json,sys; print(json.load(open(sys.argv[1]))'
                                             '["release"])', checkout + '/.tatbot-build.json'])
        except subprocess.CalledProcessError:
            release = ''
        path = _verified_controller(target, release + '/source') if release.startswith('/') else ''
    if not path:
        parser.exit(3, 'deploy: the selected units were installed and restarted, but the bus-router node has no '
                    'verified controller for the liveliness check; a full deploy of that node stamps its '
                    'checkout with one\n')
    return target, endpoint, path


def _verified_controller(target, checkout):
    """The receipt-verified `fleetctl` path for `checkout` on `target`, else ''."""
    try:
        path = remote_output(target, ['python3', checkout + '/scripts/lib/fleet_release.py',
                                      'verify', '--checkout', checkout, '--binary', 'fleetctl'])
    except subprocess.CalledProcessError:
        return ''
    return path if len(path.splitlines()) == 1 and path.endswith('/bin/fleetctl') else ''


def _verify_subscriber_units(parser, stages, nodes, requested):
    # Display subscribers intentionally publish no sensor liveliness: doing so
    # would impersonate the camera owner. Verify their units independently.
    for row in stages:
        units = [s['unit'] for s in select_services(nodes[row['node']]['services'], requested)
                 if not s.get('liveliness')]
        if not units:
            continue
        first = remote_output(row['target'], ['systemctl', 'show', '--property=Id,ActiveState,NRestarts', *units])
        time.sleep(5)
        second = remote_output(row['target'], ['systemctl', 'show', '--property=Id,ActiveState,NRestarts', *units])
        if first != second or any('ActiveState=active' not in block for block in second.split('\n\n')):
            parser.exit(5, f'deploy: selected services are not stable on {row["node"]}\n{second}\n')


def _wait_for_liveliness(target, endpoint, controller, requirements, run_dir, sha):
    query = [controller, '--connect', endpoint, 'services', '--expected-sha', sha,
             *(arg for service in requirements for arg in ('--require', service))]
    command = _ssh_command(target, query)
    deadline = time.monotonic() + 60
    while True:
        result = subprocess.run(command, capture_output=True, text=True)
        (run_dir / 'services.json').write_text(result.stdout)
        (run_dir / 'services.stderr').write_text(result.stderr)
        if result.returncode == 0:
            print(result.stdout)
            return
        if result.returncode != 5 or time.monotonic() >= deadline:
            print(result.stdout, result.stderr, file=sys.stderr)
            sys.exit(result.returncode)
        time.sleep(2)


def verify_deployment(parser, stages, nodes, requested, run_dir, sha):
    _verify_subscriber_units(parser, stages, nodes, requested)
    requirements = [f"{row['node']}/{s['liveliness']}" for row in stages
                    for s in select_services(nodes[row['node']]['services'], requested) if s.get('liveliness')]
    if not requirements:
        print('Selected subscriber services are active; inspect viewer status for frame freshness.')
        return
    # The liveliness query runs on the bus-router node with a deployed
    # controller: the workstation builds nothing and needs no bus route.
    target, endpoint, controller = bus_controller(parser, stages, nodes)
    _wait_for_liveliness(target, endpoint, controller, requirements, run_dir, sha)
    print('Selected services have matching source liveliness; hardware phase acceptance is separate.')
    verify_bus_admission(parser, target, endpoint, controller)


def verify_bus_admission(parser, target, endpoint, controller):
    """Where the router node holds the fleet bus credential, a client without it must be refused: zenohd only
    warns about configuration it cannot apply, so a router built without auth_usrpwd would admit everyone."""
    probe = ('test -f "${TATBOT_BUS_CREDENTIALS-$HOME/.config/tatbot/bus-credentials}" || exit 10; '
             f'TATBOT_BUS_CREDENTIALS= {shlex.join([controller, "--connect", endpoint, "services"])} '
             '>/dev/null 2>&1 && exit 11; exit 0')
    result = subprocess.run(_ssh_command(target, probe))
    if result.returncode == 10:
        print('The fleet bus is open: its router node holds no bus credential (docs/fleet.md).')
    elif result.returncode == 11:
        parser.exit(3, 'deploy: the bus router admits a client without the fleet credential; '
                       'rebuild zenohd with zenoh/auth_usrpwd\n')
    elif result.returncode:
        parser.exit(5, f'deploy: could not ask the bus router whether it admits strangers (exit {result.returncode})\n')
    else:
        print('The fleet bus refuses clients without the fleet credential.')


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
