"""The deployed revision in run meta and the page trim re-read at every goal."""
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
