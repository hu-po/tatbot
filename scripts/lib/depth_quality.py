"""Measured-depth admission filtering. No motion API."""
from __future__ import annotations

import numpy as np


def _edge_pixels(raw, valid, units, limit_m):
    """Mark both pixels of each valid horizontal or vertical pair over the depth limit."""
    depth_counts = raw.astype(np.int32)
    edges = np.zeros_like(valid)

    between_rows = valid[:-1] & valid[1:] & (np.abs(np.diff(depth_counts, axis=0)) * units > limit_m)
    edges[:-1] |= between_rows
    edges[1:] |= between_rows

    between_columns = valid[:, :-1] & valid[:, 1:] & (np.abs(np.diff(depth_counts, axis=1)) * units > limit_m)
    edges[:, :-1] |= between_columns
    edges[:, 1:] |= between_columns
    return edges


def filter_depth(depth, units, support=None, frames=None, temporal_mad=None, *, options=None):
    """Reject unreliable measurements; never fill or persist missing pixels.

    Defaults are conservative software filters, not physical accuracy claims.
    Legacy captures without temporal evidence record temporal_evidence: False
    and leave the low_support and unstable counts at 0.
    """
    opts = {} if options is None else options
    if not isinstance(opts, dict) or set(opts)-{
            "min_support_fraction", "max_temporal_mad_mm", "depth_edge_mm"}:
        raise ValueError("unknown depth quality settings")
    fraction = float(opts.get('min_support_fraction', .75))
    temporal_limit = float(opts.get('max_temporal_mad_mm', 1.0))*1e-3
    edge = float(opts.get('depth_edge_mm', 5.0))*1e-3
    if not (np.isfinite([units, fraction, temporal_limit, edge]).all()
            and units > 0 and 0 < fraction <= 1 and temporal_limit > 0 and edge > 0):
        raise ValueError('invalid depth quality settings')
    raw = np.asarray(depth)
    if raw.ndim != 2 or raw.dtype != np.uint16:
        raise ValueError('depth quality requires a Z16 image')
    valid = (raw > 0) & (raw < 65535)
    initial = int(valid.sum())
    counts = {'invalid': int(raw.size-initial), 'low_support': 0, 'unstable': 0, 'edge': 0}
    if support is not None:
        support = np.asarray(support)
        if (support.shape != raw.shape or not np.issubdtype(support.dtype, np.integer)
                or frames is None or not 1 <= frames <= 255
                or np.any(support < 0) or np.any(support > frames)):
            raise ValueError('invalid temporal support evidence')
        keep = support/frames >= fraction
        counts['low_support'] = int((valid & ~keep).sum())
        valid &= keep
    if temporal_mad is not None:
        mad = np.asarray(temporal_mad)
        if mad.shape != raw.shape or not np.isfinite(mad).all() or np.any(mad < 0):
            raise ValueError('invalid temporal depth deviation')
        keep = mad <= temporal_limit
        counts['unstable'] = int((valid & ~keep).sum())
        valid &= keep
    discontinuity = _edge_pixels(raw, valid, units, edge)
    counts['edge'] = int(discontinuity.sum())
    valid &= ~discontinuity
    # Every surviving adjacent pair already passed the depth-step test.
    has_neighbor = np.zeros_like(valid)
    has_neighbor[:-1] |= valid[1:]
    has_neighbor[1:] |= valid[:-1]
    has_neighbor[:, :-1] |= valid[:, 1:]
    has_neighbor[:, 1:] |= valid[:, :-1]
    counts['isolated'] = int((valid & ~has_neighbor).sum())
    valid &= has_neighbor
    return np.where(valid, raw, 0).astype(np.uint16), {
        'pixels': int(raw.size), 'accepted': int(valid.sum()), 'rejected': counts,
        'temporal_evidence': support is not None and temporal_mad is not None,
        'settings': {'min_support_fraction': fraction, 'max_temporal_mad_mm': temporal_limit*1e3,
                     'depth_edge_mm': edge*1e3},
    }
