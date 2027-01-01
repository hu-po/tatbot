"""Shared native bindings for the installed ROS and standalone builds."""
from tatbot_contracts.native import loader

__getattr__ = loader(globals())


def models():
    """A minimal standalone installation can process artwork but cannot plan arm motion."""
    module = __getattr__("native")
    if not hasattr(module, "NativeKinematics") or not hasattr(module, "NativeCollisionScene"):
        raise ImportError("Arm models require Pinocchio and Coal. Run ros/cmake/build.py with the Sim 2 "
                          "interpreter or rebuild with -DTATBOT_WITH_PINOCCHIO=ON. See ros/cmake/README.md.")
    return module
