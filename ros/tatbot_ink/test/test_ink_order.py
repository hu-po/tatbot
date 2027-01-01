"""A lighter ink is not drawn over a darker one's mark."""
from __future__ import annotations

import pytest
import tatbot_ink
from ink_designs import artwork, element, program, write
from resource_fixtures import fixture_repo, manifest, resource
from tatbot_ink.errors import CompileError
from tatbot_ink.input import read_input


def two_inks(tmp_path, first, then, *, gap=0.0, resources=None):
    """A 10 mm bar of `first` ink and, drawn after it, one of `then`, their 0.5 mm marks sharing an edge strip
    unless `gap` (m) parts them."""
    y = {first: .0100, then: .0100 + .0004 + gap}
    layers = [(ink, [element([[.003, y[ink]], [.013, y[ink]]])]) for ink in (first, then)]
    art = artwork(program(layers))
    design = read_input(art)
    repo = fixture_repo(tmp_path / 'repo')
    inks = manifest(tmp_path / 'inks.yaml', design,
                    resources or [resource('K', ink='black'), resource('R', ink='red')],
                    [('black', 'K'), ('red', 'R')])
    return write(tmp_path, art), repo, inks


def test_compile_refuses_red_after_black_where_they_touch_and_takes_red_first(tmp_path):
    path, repo, inks = two_inks(tmp_path, 'black', 'red')
    with pytest.raises(CompileError, match=r'ink order: red \(from s\d+\) draws after black, a darker ink, and their '
                                           'marks overlap by'):
        tatbot_ink.compile(path, repo=repo, inks_path=inks)
    path, repo, inks = two_inks(tmp_path / 'light-first', 'red', 'black')
    result = tatbot_ink.compile(path, repo=repo, inks_path=inks)
    assert result['stats']['ink_order'] == {'order': ['red', 'black'], 'after': [], 'pairs': []}
    assert 'drawn_after' not in result['preparation']
