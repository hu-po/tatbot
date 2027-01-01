# Native libraries without ROS

Use CMake 3.20+, a C++17 compiler, Eigen 3, Boost headers and yaml-cpp.
For Python also install Python development headers and pybind11 (2.12+ for NumPy 2).
For the tests install GoogleTest. No ROS environment or running service is needed.

```sh
cmake -S ros/cmake -B /tmp/tatbot-build -DBUILD_TESTING=ON \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local/tatbot"
cmake --build /tmp/tatbot-build -j 2
ctest --test-dir /tmp/tatbot-build --output-on-failure
cmake --install /tmp/tatbot-build
```

Pass `-DTATBOT_BUILD_PYTHON=OFF` for a pure C++ install. Supply the install
prefix in `CMAKE_PREFIX_PATH` to a downstream project, then use
`find_package(TatbotNative CONFIG REQUIRED)` and link
`Tatbot::tatbot_motion_core`.
The default motion profile is installed at
`share/tatbot_motion/config/motion.yaml` under the prefix.
`tatbot_motion` is the only package built this way, with the same source list
and floating-point contraction settings as the ROS build.

Pinocchio and Coal are optional for the standalone build. Install their CMake
packages and pass `-DTATBOT_WITH_PINOCCHIO=ON` to include the robot model,
inverse kinematics and collision bindings. The ROS build always requires them.
The minimal build handles artwork and other operations that need no robot
model. Planning, reach and collision checks require the full build. They raise
an import error if the bindings are absent. Coal makes the convex hull of a
collision mesh. ROS's Coal cannot, so the ROS build prepares those hulls.

The Python extensions live under the chosen prefix's `lib` directory. For example,
with the same interpreter used at configure time:

```sh
export PYTHONPATH="$HOME/.local/tatbot/lib${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'from tatbot_native.tatbot_motion import _native; print(_native.__file__)'
```

For a virtual environment, point CMake at the correct `Python3_EXECUTABLE`
and pass `-Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)"` if necessary.

## Preparing a source checkout

Run `python3 ros/cmake/build.py` with the Python version you will use for
drawing. This fetches the pinned pybind11 headers with uv and compiles once.
The command prints the library directory. Keep the CMake prerequisites
installed. The native cache is under `$XDG_CACHE_HOME/tatbot-native` (normally
`~/.cache/tatbot-native`), separate for each checkout, interpreter ABI and
set of C++ inputs. Clean out unused revisions when no processes use them.

For robot models in a source checkout, run the build with the Sim 2
interpreter after syncing its dependencies.

```sh
python/tatbot_sim2/.venv/bin/python ros/cmake/build.py
```

The builder detects both CMake packages in the interpreter's `cmeel.prefix`
and enables the full model build automatically. Its cache is separate from
the minimal build and keyed by the wheel installation and versions.

An installed ROS extension takes priority. In a source checkout, prebuilt
modules under `tatbot_native` on the Python path take precedence over the
cache. A first kernel call without either can build offline from cached
headers. Data-only imports do not start a build. A missing shared library or
incompatible extension raises an import error.
