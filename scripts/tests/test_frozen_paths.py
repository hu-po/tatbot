"""Frozen path identity is shared with the browser; no source reinterpretation."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from tatbot_contracts.canonical import canonical_digest
from tatbot_contracts.paths import freeze_program, validate_path_program

ROOT = Path(__file__).resolve().parents[2]


def geometry():
    return {"canvas_m": {"width": .05, "height": .075}, "inks": [{"id": "black", "color_srgb": [0, 0, 0]}],
            "layers": [{"id": "first", "ink_id": "black", "elements": [{"id": "line", "kind": "path",
                "fill": False, "closed": False, "width_m": .0005, "deposition": 1,
                "points_m": [[.001, .001], [.02, .02], [.04, .01]]}]}], "negative_space_masks": []}


def frozen():
    return freeze_program(geometry(), source_sha256='a'*64, name='frozen', adapter='dbv3-batik-paths/1')


def test_program_tampering_changes_identity_even_if_preview_unchanged():
    program, _ = frozen()
    program['layers'][0]['elements'][0]['points_m'].reverse()
    with pytest.raises(ValueError, match='digest mismatch'):
        validate_path_program(program)
    program['content_sha256'] = canonical_digest(program)
    assert validate_path_program(program) == program  # a new acquisition, not another SVG conversion


def test_frozen_program_has_browser_canonical_identity_without_svg_materializer():
    node = shutil.which('node')
    if node is None:
        pytest.skip('browser parity requires Node 22+')
    version = subprocess.check_output([node, '--version'], text=True, timeout=5).strip()
    if int(version.lstrip('v').split('.')[0]) < 22:
        pytest.skip('browser parity requires Node 22+')
    program, _ = frozen()
    code = '''import { validateContract } from './src/core/human-representation/schema.ts';
import { readFileSync } from 'node:fs';
const program = await validateContract(JSON.parse(readFileSync(0, 'utf8')), {
  expectedSchema: 'tatbot.tattoo-program/1',
});
process.stdout.write(String(program.content_sha256));'''
    process = subprocess.run([node, '--experimental-strip-types', '--input-type=module', '-e', code],
                             cwd=ROOT/'web/inkmap', input=json.dumps(program), text=True, capture_output=True, timeout=15)
    assert process.returncode == 0, process.stderr
    assert process.stdout == program['content_sha256']
