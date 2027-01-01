"""Which of tatbot's C++ files a process has mapped, and the robot description one workspace gives."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from tatbot_contracts.process import PROC, alive


def _session_kernel(path):
    # Colcon may map a symlink into build/<package> instead of site-packages.
    file = Path(path.removesuffix(' (deleted)'))
    return (file.match('tatbot_session/session') or file.match('libtatbot_*_core.so*')
            or (file.parent.name.startswith('tatbot_') and file.match('_native*.so')))


def _executable_files(pid, *, proc):
    files = {}
    for line in (proc/str(pid)/'maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if 'x' not in fields[1]:
            continue
        path = fields[5] if len(fields) == 6 else ''
        if not _session_kernel(path):
            continue
        if path.endswith(' (deleted)'):
            raise ValueError('process has unidentifiable executable mappings')
        major, minor = (int(n, 16) for n in fields[3].split(':'))
        files[path] = (os.makedev(major, minor), int(fields[4]))
    return files


def _file_identity(path, mapped):
    with Path(path).open('rb') as stream:
        before = os.fstat(stream.fileno())
        if (before.st_dev, before.st_ino) != mapped:
            raise ValueError(f'loaded file was replaced: {path}')
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError(f'mapped file changed while hashing: {path}')
    return {'path': path, 'device': before.st_dev, 'inode': before.st_ino, 'sha256': digest.hexdigest()}


def _mapped_code(stamp, proc):
    mapped = _executable_files(stamp['pid'], proc=proc)
    files = [_file_identity(path, mapped[path]) for path in sorted(mapped)]
    if not alive(stamp, proc=proc) or mapped != _executable_files(stamp['pid'], proc=proc):
        raise ValueError('process or mappings changed while collecting evidence')
    return files


def session_native_identity(stamp, *, proc=PROC):
    """Read the session's own mappings, including the C++ cores behind its bindings."""
    try:
        if not alive(stamp, proc=proc):
            raise ValueError('recorded session process is no longer live')
        return {'complete': True, 'files': _mapped_code(stamp, proc)}
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        return {'complete': False, 'files': [], 'reason': str(error)}


def _workspace_paths(repo):
    return [Path(repo)/'config/workspace.yaml',
            *sorted((Path(repo).expanduser().resolve().parent/'calib').glob('cartridge-*.json'))]


def workspace_snapshot(repo):
    """Ordered inputs and the digest of their concatenated bytes before rendering."""
    paths = _workspace_paths(repo)
    return paths, hashlib.sha256(b''.join(path.read_bytes() for path in paths)).hexdigest()


def workspace_description(repo, render):
    """(the description `render` built, the digest of the workspace it read): config/workspace.yaml and the ROS
    owner's fitted cartridges beside its repo (scripts/lib/cartridge_fit.py's calib/cartridge-<arm>.json)."""
    before = workspace_snapshot(repo)
    description = render()
    try:
        if workspace_snapshot(repo) != before:
            raise ValueError('workspace changed while constructing the launched robot description')
    except FileNotFoundError as error:
        raise ValueError('workspace changed while constructing the launched robot description') from error
    return description, before[1]
