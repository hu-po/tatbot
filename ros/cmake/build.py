"""Provision a checkout's standalone extensions outside its source tree."""
from __future__ import annotations

import fcntl
import hashlib
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROS = HERE.parent


def inputs():
    for name in ('CMakeLists.txt', 'TatbotNative.cmake', 'TatbotNativeConfig.cmake.in', 'numpy_abi.hpp', 'build.py'):
        yield HERE / name
    yield from sorted(p for p in (ROS / 'tatbot_motion/config').rglob('*') if p.is_file())
    # Nothing else is built here: calibration's binding of the session's code exists only in a ROS build.
    yield ROS / 'tatbot_motion/CMakeLists.txt'
    for subdir in ('src', 'include'):
        yield from sorted(p for p in (ROS / 'tatbot_motion' / subdir).rglob('*') if p.is_file())


def model_prefix():
    """Use the libraries of the active pin/coal wheels, never a sourced ROS overlay."""
    prefix = Path(sysconfig.get_path('purelib')) / 'cmeel.prefix'
    if all((prefix / f'lib/cmake/{name}/{name}Config.cmake').is_file() for name in ('pinocchio', 'coal')):
        return prefix.resolve()
    return None


def cache():
    # A different checkout, binary ABI or source revision must never overwrite
    # a library that a running program has mapped.
    key = hashlib.sha256(str(ROS).encode())
    prefix = model_prefix()
    if prefix:
        key.update(str(prefix).encode())
        # A wheel update may replace files in place without moving this venv.
        for path in sorted(prefix.parent.glob('*.dist-info/RECORD')):
            if path.name.startswith(('coal-', 'libcoal-', 'pin-', 'libpinocchio-', 'cmeel')):
                key.update(path.name.encode() + hashlib.sha256(path.read_bytes()).digest())
    for path in inputs():
        key.update(str(path.relative_to(ROS)).encode() + b'\0')
        key.update(hashlib.sha256(path.read_bytes()).digest())
    root = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    return root / 'tatbot-native' / sysconfig.get_config_var('SOABI') / key.hexdigest()[:24]


def build(*, offline=False):
    dest = cache()
    lib = dest / 'prefix/lib'
    complete = dest / 'complete'
    if complete.is_file():
        return lib
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not complete.is_file():
            print(f'Building standalone Tatbot kernels in {dest}', file=sys.stderr)
            configure(dest, offline)
            if cache() != dest:
                raise RuntimeError('Native sources changed during the build. Retry from the updated checkout.')
            complete.touch()
    return lib


def configure(dest, offline):
    # Only the explicit command may fetch headers.
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'VIRTUAL_ENV', 'AMENT_PREFIX_PATH', 'COLCON_PREFIX_PATH', 'CMAKE_PREFIX_PATH'):
        env.pop(key, None)
    flags = ['--offline'] if offline else []
    pybind = subprocess.check_output(
        ['uv', 'run', '--no-config', '--no-project', *flags, '--python', sys.executable,
         '--with', 'pybind11==2.13.6', 'python', '-m', 'pybind11', '--cmakedir'],
        env=env, text=True).strip()
    build_dir = dest / 'build'
    prefix = model_prefix()
    models = ['-DTATBOT_WITH_PINOCCHIO=ON', f'-DCMAKE_PREFIX_PATH={prefix}',
              '-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON'] if prefix else []
    with (dest / 'build.log').open('w') as log:
        for args in (['-S', HERE, '-B', build_dir, *models, f'-DPython3_EXECUTABLE={sys.executable}',
                      f'-Dpybind11_DIR={pybind}', f'-DCMAKE_INSTALL_PREFIX={dest}/prefix'],
                     ['--build', build_dir, '--parallel', '2'], ['--install', build_dir]):
            try:
                subprocess.run(['cmake', *args], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            except subprocess.CalledProcessError:
                # A CI container's cache goes with it, so the reason has to reach the caller's own log.
                tail = Path(log.name).read_text(errors='replace').splitlines()[-40:]
                print(f'The standalone build failed. The end of {log.name}:', *tail, sep='\n', file=sys.stderr)
                raise


if __name__ == '__main__':
    print(build())
