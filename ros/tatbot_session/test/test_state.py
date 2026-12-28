"""state.py declares every attribute the executor assigns, each in one scope."""
import ast
from pathlib import Path

from tatbot_session import state

PACKAGE = Path(state.__file__).parent
EXECUTOR = ("executor.py", "executor_page.py", "executor_track.py", "executor_ops.py")


def _assigned() -> dict[str, str]:
    """Each attribute a method of the executor or its mixins assigns on self -> where (the first place)."""
    out: dict[str, str] = {}
    for name in EXECUTOR:
        for node in ast.walk(ast.parse((PACKAGE / name).read_text())):
            if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
                    and isinstance(node.value, ast.Name) and node.value.id == "self"):
                out.setdefault(node.attr, f"{name}:{node.lineno}")
    return out


def test_every_attribute_the_executor_assigns_has_a_scope():
    declared = state.WIRING.union(*state.SCOPES.values())
    unscoped = {attr: where for attr, where in _assigned().items() if attr not in declared}
    assert not unscoped, f"give each a scope in tatbot_session/state.py, which says when it starts again: {unscoped}"


def test_no_attribute_is_declared_twice_or_for_nothing():
    names = [name for scope in state.SCOPES.values() for name in scope] + sorted(state.WIRING)
    assert sorted(set(names)) == sorted(names)
    used = set()   # as an attribute, or by its name through getattr
    for path in PACKAGE.glob("*.py"):
        if path.name != "state.py":
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Attribute):
                    used.add(node.attr)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    used.add(node.value)
    unused = set(names) - used
    assert not unused, f"declared in state.py and used nowhere in tatbot_session: {sorted(unused)}"


def test_reset_starts_each_attribute_afresh():
    class Holder:
        pass

    first, second = Holder(), Holder()
    state.reset(first, *state.SCOPES.values())
    state.reset(second, *state.SCOPES.values())
    assert first._patches == {} and first._patches is not second._patches   # a fresh one each: never a shared default
    first._hop_from, first._skins = "held", [1]
    state.reset(first, state.GOAL)
    assert first._hop_from is None and first._skins == [1]   # its own scope's only


def test_a_goal_never_sets_its_page_up_as_the_draw_before_it_left_off():
    """A draw stopped between asking for its page to be set up again and that set-up (a cancel, a LAND, an error)
    leaves the ask behind. A Touch goal sets a page up without a draw's start (node._touch): it would have taken the
    stopped draw's page as its own to keep, and a constellation's stickers as the only ones to accept."""
    import threading
    from types import SimpleNamespace

    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    ex._lock, ex.busy, ex.node = threading.Lock(), threading.Lock(), SimpleNamespace(guard=None)
    ex._again, ex._afresh = True, True   # as _set_up leaves them for the set-up a cancelled draw never made
    assert ex.begin_goal()
    assert (ex._again, ex._afresh) == (False, False)



def test_declared_state_is_read_plainly():
    """getattr(self, "_x", default) on declared state is a second start for it that nothing checks: state.bare gives
    a unit test's executor every start."""
    scoped = set().union(*state.SCOPES.values())
    guarded = {f"{name}:{node.lineno}": node.args[1].value
               for name in EXECUTOR for node in ast.walk(ast.parse((PACKAGE / name).read_text()))
               if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("getattr", "hasattr")
               and len(node.args) >= 2 and getattr(node.args[0], "id", "") == "self"
               and isinstance(node.args[1], ast.Constant) and node.args[1].value in scoped}
    assert not guarded, f"read self.<name>; a test builds its executor with state.bare: {guarded}"
