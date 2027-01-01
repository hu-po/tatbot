"""Load an installed extension or the same C++ target built outside ROS."""
from __future__ import annotations

import importlib
import importlib.util
import runpy
import subprocess
import sys
from pathlib import Path


def standalone(package: str, source: str):
    """Source checkouts alone may build locally. Never repair a broken install."""
    pkg = Path(source).absolute().parents[1]
    build = pkg.parent / 'cmake' / 'build.py'
    if not (pkg / 'src' / 'native.cpp').is_file() or not build.is_file():
        raise ImportError(f'{package}._native is missing from the installed package. Rebuild the installation.')
    if importlib.util.find_spec('tatbot_native') is None:
        try:
            prefix = runpy.run_path(str(build))['build'](offline=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise ImportError(f'Cannot load {package}. Run python3 {build} to prepare the standalone build. '
                              'See ros/cmake/README.md and the cache build.log.') from error
        sys.path.append(str(prefix))
        importlib.invalidate_caches()
    return importlib.import_module(f'tatbot_native.{package}._native')


def loader(namespace):
    """Load installed code before ROS records its mappings. Defer source builds."""
    package = namespace['__package__']
    extension = f'{package}._native'
    if importlib.util.find_spec(extension) is not None:
        namespace['native'] = importlib.import_module(extension)

    def get(name):
        if name != 'native':
            raise AttributeError(name)
        if 'native' not in namespace:
            namespace['native'] = standalone(package, namespace['__file__'])
        return namespace['native']
    return get
