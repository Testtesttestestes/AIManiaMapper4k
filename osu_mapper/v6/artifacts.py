"""Ordered feature schema, cache identity and training artifact lineage contracts."""
from __future__ import annotations

import numpy as np
from .identity import digest
from .split import verify_reviewed_manifest


def _hash(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('expected lowercase SHA-256')
    return value


def feature_schema_id(columns: list[dict]) -> str:
    """Ordered feature schema v2 with explicit boolean physical/source masks."""
    if not isinstance(columns,list) or not columns:raise ValueError('empty ordered feature schema')
    end=0;names={}
    for c in columns:
        name,start,width=c['name'],c['start'],c['width']
        if not isinstance(name,str) or not name or name in names or type(start) is not int or type(width) is not int or start!=end or width<=0:
            raise ValueError('invalid, duplicate or noncontiguous feature columns')
        if type(c.get('frame_ms')) is not int or c['frame_ms']<=0 or not isinstance(c.get('units'),str) or not c['units']:
            raise ValueError('feature timebase/units required')
        role=c.get('role');dtype=c.get('dtype')
        if role=='feature':
            if dtype not in ('float16','float32','float64') or not isinstance(c.get('availability_mask'),str) or not isinstance(c.get('padding_mask'),str):
                raise ValueError('feature must declare dtype, source and physical masks')
        elif role in ('availability_mask','padding_mask'):
            if dtype!='bool' or width!=1 or c['units']!='bool' or c.get('availability_mask') is not None or c.get('padding_mask') is not None:
                raise ValueError('mask must be an independent scalar boolean column')
        else:raise ValueError('unknown column role')
        end+=width;names[name]=c
    if not any(c['role']=='feature' for c in columns):raise ValueError('schema has no features')
    for c in columns:
        if c['role']!='feature':continue
        for key in ('availability_mask','padding_mask'):
            mask=names.get(c[key])
            if mask is None or mask['role']!=key or mask['frame_ms']!=c['frame_ms']:
                raise ValueError('missing or incompatible independent feature mask')
    return digest(['v6-ordered-feature-schema-v2',columns])


def validate_feature_tensor(tensor: np.ndarray,columns: list[dict],*,schema_id: str) -> None:
    """Validate packed numeric columns before interpreting data as model features."""
    if feature_schema_id(columns)!=schema_id:raise ValueError('feature schema identity mismatch')
    a=np.asarray(tensor)
    if a.ndim!=2 or a.shape[1]!=sum(c['width'] for c in columns) or not np.issubdtype(a.dtype,np.floating):
        raise ValueError('invalid packed feature tensor')
    # Packed cache currently uses one common frame rate; heterogeneous
    # native rates must be aligned separately before packing.
    if len({c['frame_ms'] for c in columns})!=1:raise ValueError('packed tensor has mixed frame clocks')
    names={c['name']:c for c in columns}
    for c in columns:
        x=a[:,c['start']:c['start']+c['width']]
        if c['role'] in ('availability_mask','padding_mask'):
            if not np.all((x==0)|(x==1)):raise ValueError('nonboolean packed mask')
        else:
            avail=a[:,names[c['availability_mask']]['start']]
            physical=a[:,names[c['padding_mask']]['start']]
            if np.any((avail==1)&(physical!=1)):raise ValueError('source known in padding')
            if not np.isfinite(x[(avail==1)&(physical==1)]).all():raise ValueError('nonfinite observed source')
            if np.any((avail==1)&(physical==1)) and not np.isfinite(x[(avail==1)&(physical==1)].astype(c['dtype'])).all():
                raise ValueError('feature exceeds declared dtype')


def feature_cache_key(*, audio_sha256: str, producer_sha256: str, schema: list[dict], config: dict, encoder_weights: dict[str, str]) -> str:
    if not isinstance(config, dict) or not isinstance(encoder_weights, dict):
        raise ValueError('feature config and weight identities required')
    return digest(['v6-feature-cache-v1', _hash(audio_sha256), _hash(producer_sha256),
                   feature_schema_id(schema), config, {k: _hash(v) for k,v in encoder_weights.items()}])


def verify_training_lineage(artifact: dict, frozen: dict, *, inventory: dict, review: dict) -> None:
    """Verify declared input membership. Does not prove a producer's claim by itself."""
    verify_reviewed_manifest(frozen,inventory,review)
    if artifact.get('manifest_sha256') != frozen['manifest_sha256']:
        raise ValueError('artifact belongs to a different split or unknown lineage')
    _hash(artifact.get('artifact_sha256'))
    used = artifact.get('training_record_ids')
    if not isinstance(used, list) or not used or not all(isinstance(r,str) for r in used) or len(set(used)) != len(used):
        raise ValueError('explicit unique training record IDs required')
    train = {r['record_id'] for r in frozen['records'] if r['split'] == 'train' and r['human_target']}
    if not set(used) <= train:
        raise ValueError('artifact lineage contains unknown, nonhuman or held-out records')
