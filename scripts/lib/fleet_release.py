"""A release's build receipt: what a deploy built, what a launcher may run.

`build` runs on the build node as the last line of a full deploy's remote build
and writes `<stage>/build.json`, a `tatbot.receipt/1` of kind `build` naming the
source sha and the sha256 of every binary a checkout resolves through it: the
bus controller. The receipt also
hashes staged service executables for an exact same-source build reuse check. `verify` runs where a launcher runs -- the
mirror checkout a full deploy stamped with `.tatbot-build.json`, a Gitless
viewer overlay verified against its source manifest, or a release's own
`source/` -- and refuses when the checkout has moved past its receipt,
carries tracked edits, or any named binary no longer has the digest the deploy
recorded. None of the three commands (`build`, `verify`, `reusable`) runs cargo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from fleet_source import verify_archive, verify_overlay
from tatbot_digest import sha256_file

SCHEMA = 'tatbot.receipt/1'
KIND = 'build'
RECEIPT = 'build.json'
STAMP = '.tatbot-build.json'

# What a checkout resolves through its receipt, relative to the release
# directory. The bus controller is staged into bin/. Keep the stamped release
# protected from pruning for as long as a checkout uses it.
LAUNCH_BINARIES = {
    'fleetctl': 'bin/fleetctl',
}
SHA1 = re.compile(r'[0-9a-f]{40}\Z')
SHA256 = re.compile(r'[0-9a-f]{64}\Z')
INCOMPLETE = 'build.incomplete'


def _component_path(stage: Path, relative: str) -> Path:
    """Resolve a staged artifact without accepting an escaping receipt path."""
    if not isinstance(relative, str):
        raise ValueError('invalid component path type')
    path = Path(relative)
    if path.is_absolute() or not path.parts or '..' in path.parts:
        raise ValueError(f'invalid component path: {relative}')
    result = stage / path
    # uv's venv interpreter is normally a leaf symlink into its pinned Python
    # toolchain. Hash the executable it actually runs, while refusing a parent
    # symlink that could redirect an arbitrary component tree out of a release.
    if not result.parent.resolve().is_relative_to(stage.resolve()):
        raise ValueError(f'component path escapes release: {relative}')
    return result


def _hash_launch_binaries(stage: Path, binaries) -> dict:
    unknown = sorted(set(binaries) - set(LAUNCH_BINARIES))
    if unknown:
        raise ValueError('not a launch binary: ' + ', '.join(unknown))
    named = {}
    for name in sorted(set(binaries)):
        path = _component_path(stage, LAUNCH_BINARIES[name])
        if not path.is_file() or not (path.stat().st_mode & 0o111):
            raise ValueError(f'launch binary missing or not executable: {path}')
        named[name] = {'path': str(path), 'sha256': sha256_file(path)}
    if not named:
        raise ValueError('a build receipt names at least one launch binary')
    return named


def _hash_components(stage: Path, components) -> dict:
    named = {}
    for relative in sorted(set(components)):
        path = _component_path(stage, relative)
        if not path.is_file():
            raise ValueError(f'component missing: {path}')
        named[relative] = sha256_file(path)
    return named


def build(stage: Path, source_sha: str, node: str, features, binaries, components=()) -> dict:
    """The receipt for `stage`; every named binary must exist and be executable."""
    if not stage.is_absolute():
        raise ValueError('release root must be absolute')
    if not SHA1.match(source_sha):
        raise ValueError('invalid source identity')
    named = _hash_launch_binaries(stage, binaries)
    named_components = _hash_components(stage, components)
    return {'schema': SCHEMA, 'kind': KIND, 'source_sha': source_sha, 'node': node,
            'release': str(stage), 'features': sorted(set(features)), 'binaries': named,
            'components': named_components}


def load(path: Path) -> dict:
    """The receipt at `path`, refused unless it has the build receipt's shape."""
    try:
        receipt = json.loads(path.read_bytes())
    except FileNotFoundError:
        raise ValueError(f'no build receipt at {path}; deploy first') from None
    if not _receipt_shape(receipt):
        raise ValueError(f'invalid build receipt at {path}')
    _validate_binaries(receipt, path)
    _validate_components(receipt, path)
    _validate_legacy_trees(receipt, path)
    return receipt


def _validate_binaries(receipt, path):
    for name, record in receipt['binaries'].items():
        if (name not in LAUNCH_BINARIES or not isinstance(record, dict)
                or not isinstance(record.get('path'), str)
                or not SHA256.match(str(record.get('sha256', '')))):
            raise ValueError(f'invalid build receipt binary {name!r} at {path}')


def _validate_components(receipt, path):
    for relative, digest in receipt.get('components', {}).items():
        _component_path(Path(receipt['release']), relative)
        if not SHA256.match(str(digest)):
            raise ValueError(f'invalid build receipt component {relative!r} at {path}')


def _validate_legacy_trees(receipt, path):
    """Older build receipts can still reach install and verify through a checkout stamp."""
    for relative, record in receipt.get('generated_trees', {}).items():
        _component_path(Path(receipt['release']), relative)
        if not _tree_record(record):
            raise ValueError(f'invalid generated tree receipt {relative!r} at {path}')
    for relative, record in receipt.get('python_toolchains', {}).items():
        if (relative not in receipt.get('generated_trees', {})
                or not isinstance(record, dict)
                or not isinstance(record.get('path'), str)
                or not Path(record['path']).is_absolute()
                or not _tree_record(record)):
            raise ValueError(f'invalid Python toolchain receipt {relative!r} at {path}')


def _receipt_shape(receipt) -> bool:
    if not isinstance(receipt, dict):
        return False
    release = receipt.get('release')
    if not isinstance(release, str):
        return False
    return all((receipt.get('schema') == SCHEMA, receipt.get('kind') == KIND,
                SHA1.match(str(receipt.get('source_sha', ''))) is not None,
                Path(release).is_absolute(), isinstance(receipt.get('features'), list),
                isinstance(receipt.get('binaries'), dict), bool(receipt.get('binaries')),
                isinstance(receipt.get('components', {}), dict),
                isinstance(receipt.get('generated_trees', {}), dict),
                isinstance(receipt.get('python_toolchains', {}), dict)))


def _tree_record(record):
    return (isinstance(record, dict) and SHA256.match(str(record.get('sha256', ''))) is not None
            and type(record.get('entries')) is int and record['entries'] > 0
            and type(record.get('file_bytes')) is int and record['file_bytes'] >= 0)


def checkout_identity(checkout: Path, expected: str, release: Path | None = None) -> str:
    """Verify the selected checkout form against its retained source identity."""
    if (checkout / '.git').exists():
        head = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
        if subprocess.check_output(['git', '-C', str(checkout), 'status', '--porcelain',
                                    '--untracked-files=no'], text=True).strip():
            raise ValueError('checkout has tracked edits')
        return head
    if checkout.name == 'source' and (checkout.parent / RECEIPT).is_file():
        return verify_archive(checkout, expected)
    overlay = checkout / '.tatbot-deploy.json'
    if overlay.is_file() and release is not None:
        if json.loads(overlay.read_bytes()).get('source_commit') != expected:
            raise ValueError('viewer overlay source differs from its build receipt')
        return verify_overlay(checkout, release / 'source-manifest.json', expected)
    raise ValueError('neither a git checkout nor a built release')


def _verify_launch_binaries(release: Path, binaries: dict) -> None:
    for name, record in binaries.items():
        path = Path(record['path'])
        expected = _component_path(release, LAUNCH_BINARIES[name])
        if path != expected:
            raise ValueError(f'launch binary path differs: {name} at {path}')
        if not path.is_file() or not (path.stat().st_mode & 0o111):
            raise ValueError(f'launch binary missing or not executable: {name} at {path}')
        if sha256_file(path) != record['sha256']:
            raise ValueError(f'launch binary changed since its build: {name} at {path}')


def _verify_components(release: Path, components: dict) -> None:
    for relative, digest in components.items():
        path = _component_path(release, relative)
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f'component changed since its build: {relative} at {path}')


def verify(checkout: Path) -> dict:
    """The receipt that binds `checkout`, or a ValueError naming what moved."""
    receipt_path = (checkout.parent / RECEIPT if checkout.name == 'source' and not (checkout / '.git').exists()
                    else checkout / STAMP)
    receipt = load(receipt_path)
    release = Path(receipt['release'])
    if (release / INCOMPLETE).exists():
        raise ValueError('previous build did not finish')
    head = checkout_identity(checkout, receipt['source_sha'], release)
    if head != receipt['source_sha']:
        raise ValueError(f'checkout is at {head[:12]}, the build receipt names {receipt["source_sha"][:12]}; '
                         'deploy this revision or check out the built one')
    if not release.is_dir():
        raise ValueError(f'the built release is gone: {receipt["release"]}')
    _verify_launch_binaries(release, receipt['binaries'])
    _verify_components(release, receipt.get('components', {}))
    return receipt


def _verify_receipt_binding(receipt: dict, stage: Path, source_sha: str, node: str,
                            features, binaries, components) -> None:
    if (receipt['source_sha'] != source_sha or receipt.get('node') != node
            or receipt['release'] != str(stage)
            or receipt['features'] != sorted(set(features))
            or set(receipt['binaries']) != set(binaries)
            or set(receipt.get('components', {})) != set(components)
            or receipt.get('generated_trees')):
        raise ValueError('build component set differs')
    for name, record in receipt['binaries'].items():
        if record['path'] != str(stage / LAUNCH_BINARIES[name]):
            raise ValueError(f'launch binary path differs: {name}')


def reusable(stage: Path, source_sha: str, node: str, features, binaries,
             components, manifest_sha256: str) -> dict:
    """Prove a complete same-source build before skipping all build commands."""
    if (stage / INCOMPLETE).exists():
        raise ValueError('previous build did not finish')
    if (stage / 'build.sha').read_text() != source_sha:
        raise ValueError('build source differs')
    manifest = (stage / 'source-manifest.json').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != manifest_sha256:
        raise ValueError('source manifest differs')
    receipt = verify(stage / 'source')
    _verify_receipt_binding(receipt, stage, source_sha, node, features, binaries, components)
    return receipt


def _add_stage_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument('--stage', type=Path, required=True)
    subparser.add_argument('--sha', required=True)
    subparser.add_argument('--node', required=True)
    subparser.add_argument('--features', default='', help='comma-separated build features to record')
    subparser.add_argument('--binary', action='append', default=[], choices=sorted(LAUNCH_BINARIES),
                           help='a launch binary the receipt must name; repeatable')
    subparser.add_argument('--component', action='append', default=[],
                           help='release-relative staged service artifact; repeatable')


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    builder = commands.add_parser('build', help='write <stage>/build.json after a deploy build')
    _add_stage_args(builder)
    verifier = commands.add_parser('verify', help='check a checkout against its build receipt')
    verifier.add_argument('--checkout', type=Path, required=True)
    verifier.add_argument('--binary', choices=sorted(LAUNCH_BINARIES),
                          help='print this binary\'s verified path instead of the receipt')
    verifier.add_argument('--feature', action='append', default=[],
                          help='a daemon feature the receipt must carry; repeatable')
    reuse = commands.add_parser('reusable', help='verify a complete staged build for exact reuse')
    _add_stage_args(reuse)
    reuse.add_argument('--manifest-sha256', required=True)
    return parser


def _parse_features(raw: str) -> list[str]:
    return [f for f in raw.split(',') if f]


def _cmd_build(args) -> None:
    stage = args.stage.resolve()
    receipt = build(stage, args.sha, args.node, _parse_features(args.features),
                    args.binary, args.component)
    temporary = stage / (RECEIPT + '.next')
    temporary.write_text(json.dumps(receipt, indent=2) + '\n')
    temporary.replace(stage / RECEIPT)
    (stage / INCOMPLETE).unlink(missing_ok=True)
    print(stage / RECEIPT)


def _cmd_reusable(args) -> None:
    reusable(args.stage.resolve(), args.sha, args.node, _parse_features(args.features),
             args.binary, args.component, args.manifest_sha256)
    print(args.sha)


def _cmd_verify(args) -> None:
    receipt = verify(args.checkout.resolve())
    absent = sorted(set(args.feature) - set(receipt['features']))
    if absent:
        raise ValueError('the daemon was built without ' + ', '.join(absent)
                         + '; the release carries ' + (', '.join(receipt['features']) or 'no features'))
    if args.binary:
        if args.binary not in receipt['binaries']:
            raise ValueError(f'the build receipt names no {args.binary}')
        print(receipt['binaries'][args.binary]['path'])
    else:
        print(json.dumps(receipt, indent=2))


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {'build': _cmd_build, 'reusable': _cmd_reusable, 'verify': _cmd_verify}
    try:
        handlers[args.command](args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(3, f'fleet release refused: {error}\n')


if __name__ == '__main__':
    main()
