"""Pen identity, native readback and per-path widths cross the acquisition boundary."""
from __future__ import annotations

from pathlib import Path

from drawingbot.artifacts import digest
from drawingbot.job import load_job
from drawingbot.native_export import decode_export
from drawingbot.pens import verify_pen_readback
from drawingbot.recipe import read_json


def test_pinned_native_multicolor_export_has_verified_identity_widths_and_replay(tmp_path):
    fixture = Path(__file__).with_name('fixtures') / 'dbv3-multicolor'
    record = read_json(fixture / 'fixture.json')
    assert record['software']['version'] == '1.6.22'
    assert record['replay_exact_matches'] == {'normalized.svg': True}
    assert digest(fixture / 'normalized.svg') == record['normalized_sha256']
    # The native input is a generated RGB contour fixture, bound to exact bytes.
    from drawingbot.artifacts import write_json
    write_json(tmp_path / 'job.json', {**record['job'], 'source': {**record['job']['source'],
                        'file': str(fixture / 'source.png')}})
    job, _ = load_job(tmp_path / 'job.json')
    effective = record['effective']
    assert verify_pen_readback(job['drawing_set'], effective['drawing_set'], job['pen_width_mm']) == effective['drawing_set']
    geometry, audit = decode_export((fixture / 'normalized.svg').read_text(), chord_error_m=5e-6,
                                   pen_width_m=.0005, pens=effective['drawing_set']['pens'])
    assert [row['id'] for row in geometry['inks']] == ['red', 'black-wide', 'black']
    assert [layer['ink_id'] for layer in geometry['layers']] == ['red', 'black-wide', 'black']
    assert [layer['elements'][0]['width_m'] for layer in geometry['layers']] == [.00075, .001, .0005]
    assert {row['id']: row['raw_path_count'] for row in audit['pens']} == {
        'black': 1, 'red': 2, 'black-wide': 2, 'unused': 0, 'disabled': 0}
