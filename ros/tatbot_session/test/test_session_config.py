"""The deployed revision in run meta, the page trim re-read at every goal, the trim's sign, and the page
taken from the installed print."""
import json

from tatbot_description import repo_root
from tatbot_session import config


def test_revision_reads_deploys_file(tmp_path):
    assert config.revision(tmp_path) is None
    (tmp_path / "REVISION").write_text("0123abcd\ndirty=1\n")
    assert config.revision(tmp_path) == {"sha": "0123abcd", "dirty": True}
    (tmp_path / "REVISION").write_text("0123abcd\ndirty=0\n")
    assert config.revision(tmp_path) == {"sha": "0123abcd", "dirty": False}


def test_page_trim_is_read_from_the_launched_stack_yaml(tmp_path):
    path = tmp_path / "stack.yaml"
    assert config.page_trim(None) is None and config.page_trim(str(path)) is None
    path.write_text("page:\n  trim:\n    xarm: [0.0012, -0.0005]\n")
    assert config.page_trim(str(path)) == {"xarm": [0.0012, -0.0005]}
    path.write_text("page: {}\n")
    assert config.page_trim(str(path)) == {}


def test_the_page_comes_from_the_installed_print(tmp_path):
    """`ros up` takes the page's size and clear centre from the print page.pattern_id names (an 83 x 127 mm print
    here); without one installed, stack.yaml's own page stands."""
    page = {"source": "stencil", "pattern_id": "stencil-half", "size_m": [0.100, 0.150], "clear_m": [0.062, 0.112],
            "max_lost_s": 5.0}
    assert config.print_page(repo_root(None), page, tmp_path) == {**page, "geometry": "stack.yaml"}
    installed = tmp_path / "stencils" / "references" / "stencil-half"
    installed.mkdir(parents=True)
    (installed / "tracking.json").write_text(json.dumps({
        "pattern_id": "stencil-half", "page_mm": [83.0, 127.0],
        "clear_center_uv": [19 / 83, 19 / 127, 64 / 83, 108 / 127]}))
    found = config.print_page(repo_root(None), page, tmp_path)
    assert found == {"source": "stencil", "pattern_id": "stencil-half", "size_m": [0.083, 0.127],
                     "clear_m": [0.045, 0.089], "max_lost_s": 5.0, "geometry": "print stencil-half"}

    constellation_page = {**page, "source": "constellation"}
    assert config.print_page(repo_root(None), constellation_page, tmp_path) == {
        **constellation_page, "geometry": "stack.yaml",
    }
