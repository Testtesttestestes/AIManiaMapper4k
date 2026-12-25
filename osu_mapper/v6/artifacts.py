"""Ordered feature schema, cache identity and training artifact lineage contracts."""
from __future__ import annotations

from .identity import digest
from .split import verify_frozen


def _hash(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('expected lowercase SHA-256')
    return value


def feature_schema_id(columns: list[dict]) -> str:
    """Column order is semantic. Missing-source/padding masks are explicit columns."""
    if not isinstance(columns, list) or not columns:
        raise ValueError('empty ordered feature schema')
    end, names = 0, set()
    for c in columns:
        name, start, width = c['name'], c['start'], c['width']
        if not isinstance(name, str) or not name or name in names or type(start) is not int or type(width) is not int or start != end or width <= 0:
            raise ValueError('invalid, duplicate or noncontiguous feature columns')
        if type(c.get('frame_ms')) is not int or c['frame_ms'] <= 0 or not isinstance(c.get('units'), str) or not c['units']:
            raise ValueError('feature timebase/units required')
        end += width
        names.add(name)
    for c in columns:
        if c.get('availability_mask') is not None and c['availability_mask'] not in names:
            raise ValueError('missing availability mask column')
    return digest(['v6-ordered-feature-schema-v1', columns])


def feature_cache_key(*, audio_sha256: str, producer_sha256: str, schema: list[dict], config: dict, encoder_weights: dict[str, str]) -> str:
    if not isinstance(config, dict) or not isinstance(encoder_weights, dict):
        raise ValueError('feature config and weight identities required')
    return digest(['v6-feature-cache-v1', _hash(audio_sha256), _hash(producer_sha256),
                   feature_schema_id(schema), config, {k: _hash(v) for k,v in encoder_weights.items()}])


def verify_training_lineage(artifact: dict, frozen: dict) -> None:
    """Verify declared input membership. Does not prove a producer's claim by itself."""
    verify_frozen(frozen)
    if artifact.get('manifest_sha256') != frozen['manifest_sha256']:
        raise ValueError('artifact belongs to a different split or unknown lineage')
    _hash(artifact.get('artifact_sha256'))
    used = artifact.get('training_record_ids')
    if not isinstance(used, list) or not used or not all(isinstance(r,str) for r in used) or len(set(used)) != len(used):
        raise ValueError('explicit unique training record IDs required')
    train = {r['record_id'] for r in frozen['records'] if r['split'] == 'train' and r['human_target']}
    if not set(used) <= train:
        raise ValueError('artifact lineage contains unknown, nonhuman or held-out records')
