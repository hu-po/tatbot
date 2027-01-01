"""Check a sourced colcon install before reporting a successful build. Starts no ROS nodes."""
from __future__ import annotations

import os
import sys
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path


def _loaded_cores() -> set[Path]:
    from tatbot_contracts.process import process_stamp
    from tatbot_contracts.ros_runtime import session_native_identity

    identity = session_native_identity(process_stamp(os.getpid()))
    if not identity["complete"]:
        raise ImportError(f"cannot verify native libraries: {identity['reason']}")
    return {Path(row["path"]) for row in identity["files"] if Path(row["path"]).match("libtatbot_*_core.so*")}


def _check_cores(install: Path, packages, loaded: set[Path]) -> None:
    # A binding can come from this install while the loader finds an older
    # ABI-compatible core earlier on LD_LIBRARY_PATH. Follow colcon symlinks.
    for package, *_ in packages:
        library = f"lib{package}_core.so"
        expected = install / package / "lib" / library
        if not expected.exists():
            expected = install / "lib" / library  # merged install
        actual = {path for path in loaded if path.name == library or path.name.startswith(library + ".")}
        if not expected.is_file() or actual != {expected.resolve()}:
            raise ImportError(f"{package} must load {library} from {install.absolute()}, got {sorted(map(str, actual))}")


PROGRAMS = {
    "tatbot_session": ("session", "client", "machine_hold", "recorder"),
    "tatbot_bridge": ("bridge",),
    "tatbot_bringup": ("activate_controllers",),
}


def _check_programs(install: Path) -> None:
    for package, names in PROGRAMS.items():
        for name in names:
            relative = Path("lib") / package / name
            program = install / package / relative
            if not program.is_file():
                program = install / relative
            if not program.is_file() or not os.access(program, os.X_OK):
                raise ImportError(f"missing executable {relative} in {install}")
            with program.open("rb") as executable:
                if executable.read(4) != b"\x7fELF":
                    raise ImportError(f"{program} must be the native {name} executable")


def check(install: Path) -> None:
    # Import as one process, like calibration. A previous overlay or an older binding
    # with the same module name must not stand in for the packages we just built.
    packages = [
        ("tatbot_motion", "validate_motion_yaml", "plan_travel", "fit_height", "station_guard", "blend_corners"),
        ("tatbot_session", "fit_plane_irls", "fit_quadric_curved", "pen_up_joint_move"),
    ]
    for package, *entries in packages:
        module = import_module(f"{package}._native")
        path = Path(module.__file__)
        # Test the import path before resolving symlinks into colcon's build directory.
        if not path.is_relative_to(install.absolute()) or not path.name.endswith(tuple(EXTENSION_SUFFIXES)):
            raise ImportError(f"{package} must load its native extension from {install.absolute()}, got {path}")
        for entry in entries:
            if not callable(getattr(module, entry, None)):
                raise ImportError(f"{path} lacks {entry}, rebuild {package}")
        print(f"{package} native extension loaded from {path}")
    _check_programs(install)
    _check_cores(install, packages, _loaded_cores())


if __name__ == "__main__":
    check(Path(sys.argv[1]))
