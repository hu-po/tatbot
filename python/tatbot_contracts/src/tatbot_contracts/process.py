"""Linux process identity for ROS runtime evidence."""
import re
from functools import cache
from pathlib import Path

PROC = Path('/proc')


def _stat(root):
    # Linux comm may contain spaces, ')' or non-UTF-8 bytes.
    return (root/'stat').read_bytes().rpartition(b')')[2].split()


def process_stamp(pid, *, proc=PROC):
    """Boot and start ticks disambiguate PID reuse; a zombie is not a live runtime."""
    if type(pid) is not int or pid <= 0:
        raise ValueError('invalid process ID')
    fields = _stat(proc/str(pid))
    if fields[0] in (b'Z', b'X', b'x'):
        raise ValueError('process has exited')
    return {'pid': pid, 'process_start': fields[19].decode('ascii'),
            'boot_id': (proc/'sys/kernel/random/boot_id').read_text().strip()}


def alive(stamp, *, proc=PROC):
    try:
        return process_stamp(stamp['pid'], proc=proc) == {k: stamp[k] for k in ('pid', 'process_start', 'boot_id')}
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return False


def is_libpython(name):
    return bool(re.fullmatch(r'libpython[\d.]*[a-z]*\.so[.\d]*', name))


def is_python_executable(binary):
    return bool(re.fullmatch(r'(?:python|pypy)[\d.]*[dt]?', binary))


def _parent_index(proc):
    """Kernels without CONFIG_PROC_CHILDREN still expose process parents in stat."""
    children = {}
    for entry in proc.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            parent = int(_stat(entry)[1])
        except (FileNotFoundError, ProcessLookupError):
            if entry.exists():
                raise
            continue  # unrelated process exited while walking /proc
        children.setdefault(parent, set()).add(int(entry.name))
    return children


def _children(pid, proc, index):
    children = set()
    # A multithreaded launcher may fork from a thread other than its leader.
    tasks = list((proc/str(pid)/'task').iterdir())
    if not tasks:
        raise ValueError('no tasks during inspection')
    for task in tasks:
        try:
            children.update(map(int, (task/'children').read_text().split()))
        except FileNotFoundError:
            if task.exists():
                # The kernel reports the thread group leader as the parent.
                return index(proc).get(pid, set())
    return children


def _runtime(pid, parent, proc, index):
    """Inspect the executable and file-backed code without recording argv or environment."""
    stamp = process_stamp(pid, proc=proc)
    root = proc/str(pid)
    if parent is not None and int(_stat(root)[1]) != parent:
        raise ValueError('child left the observed process tree')
    exe = (root/'exe').readlink()
    libraries = set()
    files = 0
    for line in (root/'maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and 'x' in fields[1] and fields[5].startswith('/'):
            files += 1
            name = Path(fields[5].removesuffix(' (deleted)')).name
            if is_libpython(name):
                libraries.add(name)
    if not files:
        raise ValueError('no mapped executable files')
    children = _children(pid, proc, index)
    if not alive(stamp, proc=proc) or (root/'exe').readlink() != exe:
        raise ValueError('process changed during inspection')
    binary = exe.name.removesuffix(' (deleted)')
    interpreter = is_python_executable(binary)
    return {**stamp, 'executable': binary, 'python_executable': interpreter,
            'libpython': sorted(libraries)}, children


def interpreter_snapshot(pid, *, proc=PROC):
    """Sample a live Linux process tree. Missing evidence is distinct from no Python observed."""
    # At most one /proc walk per sample. Recheck each discovered parent
    # relationship while inspecting the child, just as with task/children.
    index = cache(_parent_index)
    pending = [(pid, None)]
    seen, processes, errors = set(), [], []
    while pending:
        current, parent = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            row, children = _runtime(current, parent, proc, index)
        except (OSError, ValueError, IndexError) as error:
            errors.append({'pid': current, 'reason': str(error)})
            continue
        processes.append(dict(row, parent=parent))
        pending.extend((child, current) for child in sorted(children, reverse=True))
    found = any(row['python_executable'] or row['libpython'] for row in processes)
    return {'root': pid, 'processes': processes, 'errors': errors,
            'python_detected': found if found or not errors else None}
