"""Frozen content-family splits. Never use directory names or crop IDs as groups.

Exact byte identities + conservative chart/metadata evidence + explicit reviewed
families and lineage. Automatic grouping is not a claim of exhaustive acoustic
near-duplicate detection; freeze requires a reviewed inventory and decisions.
"""
from __future__ import annotations

from collections import defaultdict
import math

from osu_mapper.hybrid.beatmap import Note
from osu_mapper.hybrid.rate_groups import find_rate_versions
from .identity import digest


def verify_digest(obj: dict, key: str) -> None:
    if obj.get(key) != digest({k: v for k, v in obj.items() if k != key}):
        raise ValueError(f'{key} mismatch')


def components(inventory: dict, review: dict) -> tuple[dict, list[dict]]:
    verify_digest(inventory, 'inventory_sha256')
    if inventory.get('version')!=2 or not inventory['ready_for_review'] or review.get('inventory_sha256') != inventory['inventory_sha256']:
        raise ValueError('incomplete source inventory or review bound to another inventory')
    if review.get('family_review_complete') is not True or not isinstance(review.get('evidence'), str) or not review['evidence'].strip():
        raise ValueError('explicit alias/audio family review and evidence required')
    if review.get('rejections_sha256') != digest(inventory['rejected']):
        raise ValueError('source exclusions/quarantine must be acknowledged by review')
    rows = {}
    for r in inventory['records']:
        rid = r['record_id']
        if rid not in rows:
            rows[rid] = {**r, 'locations': [r['source']]}
        else:
            old = rows[rid]
            if any(old[k] != r[k] for k in r if k != 'source'):
                raise ValueError('record ID collision')
            old['locations'].append(r['source'])
    decisions = review.get('decisions', {})
    if set(decisions) != set(rows):
        raise ValueError('every chart record needs a reviewed provenance decision')
    parent = {rid: rid for rid in rows}
    edges: list[dict] = []

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def union(a, b, reason):
        if a not in parent or b not in parent:
            raise ValueError('unknown provenance/group member')
        if a == b:
            return
        x, y = sorted([find(a), find(b)])
        if x != y:
            parent[y] = x
            edges.append({'left': a, 'right': b, 'reason': reason})

    groups = defaultdict(list)
    lineage = {}
    charts = {}
    for rid, r in rows.items():
        d = decisions[rid]
        kind = d.get('kind')
        if kind not in ('human', 'derived', 'self', 'synthetic', 'exclude') or not isinstance(d.get('evidence'), str) or not d['evidence'].strip():
            raise ValueError('reviewed provenance and evidence required')
        parents = d.get('parents', [])
        if not isinstance(parents, list) or not all(isinstance(p, str) and p in rows for p in parents) or rid in parents or len(set(parents)) != len(parents):
            raise ValueError('invalid parent IDs')
        if kind in ('derived', 'self') and not parents:
            raise ValueError('derived/self must have traceable parents')
        if kind == 'human' and parents:
            raise ValueError('human target cannot be marked as derived')
        lineage[rid] = parents
        r['provenance'] = kind
        r['review'] = d
        for key in ('source_sha256', 'audio_sha256', 'chart_sha256', 'notes_sha256'):
            groups[(key, r[key])].append(rid)
        for name in r['aliases']:
            groups[('metadata_alias', name)].append(rid)
        set_id = r.get('set_id', '')
        if set_id.isdigit() and int(set_id) > 0:
            groups[('osu_set_id', set_id)].append(rid)
        beatmap_id=r.get('beatmap_id','')
        if beatmap_id.isdigit() and int(beatmap_id)>0:
            groups[('osu_beatmap_id',beatmap_id)].append(rid)
        families = d.get('families', [])
        if not isinstance(families, list) or not all(isinstance(f, str) and f.strip() for f in families):
            raise ValueError('invalid reviewed family IDs')
        for f in families:
            groups[('reviewed_family', f)].append(rid)
        # The manually reviewed fingerprint may link encodings/aliases of the same audio.
        fp = d.get('audio_identity')
        if fp is not None:
            if not isinstance(fp, str) or not fp.strip():
                raise ValueError('invalid reviewed audio identity')
            groups[('reviewed_audio_identity', fp)].append(rid)
        notes = [Note(*n) for n in r['notes']]
        charts[(rid, False)] = notes
        charts[(rid, True)] = [Note(n.start, 3-n.col, n.end, n.ln) for n in notes]

    visited, visiting = set(), set()
    def walk(rid):
        if rid in visiting:
            raise ValueError('cyclic provenance')
        if rid in visited:
            return
        visiting.add(rid)
        for p in lineage[rid]:
            walk(p)
            union(rid, p, 'provenance_parent')
        visiting.remove(rid)
        visited.add(rid)
    for rid in sorted(rows):
        walk(rid)
    for (reason, _), ids in sorted(groups.items()):
        for rid in sorted(set(ids))[1:]:
            union(min(ids), rid, reason)
    for a, b, rate in find_rate_versions(charts):
        if a[0] != b[0]:
            union(a[0], b[0], f'chart_rate_or_mirror_candidate:{rate}')
    # exact mirror and short chart signatures have no min-length threshold
    mirror = defaultdict(list)
    for rid, r in rows.items():
        a = sorted(r['notes'])
        b = sorted((n[0], 3-n[1], n[2], n[3]) for n in a)
        mirror[min(digest(a), digest(b))].append(rid)
    for ids in mirror.values():
        for rid in sorted(set(ids))[1:]:
            union(min(ids), rid, 'exact_mirror_notes')
    result = defaultdict(list)
    for rid in sorted(rows):
        result[find(rid)].append(rid)
    for ids in result.values():
        cid = digest(['v6-content-family-v1', ids])
        for rid in ids:
            rows[rid]['component_id'] = cid
    return rows, edges


def freeze(inventory: dict, review: dict, *, seed: int = 42, dev_fraction: float = .1, test_fraction: float = .1) -> dict:
    if type(seed) is not int or seed < 0 or not (math.isfinite(dev_fraction) and math.isfinite(test_fraction) and 0 < dev_fraction < 1 and 0 < test_fraction < 1 and dev_fraction + test_fraction < 1):
        raise ValueError('invalid split configuration')
    rows, edges = components(inventory, review)
    revision_groups=defaultdict(list)
    for rid,r in rows.items():
        bid=r.get('beatmap_id','')
        if r['provenance']=='human' and bid.isdigit() and int(bid)>0:
            revision_groups[bid].append(rid)
    primary={rid for rid,r in rows.items() if r['provenance']=='human'}
    for ids in revision_groups.values():
        if len(ids)<2:continue
        roles={rid:rows[rid]['review'].get('revision_role') for rid in ids}
        if list(roles.values()).count('primary')!=1 or any(role not in ('primary','alternate') for role in roles.values()):
            raise ValueError('duplicate human BeatmapID needs exactly one reviewed primary and explicit alternates')
        primary.difference_update(rid for rid,role in roles.items() if role=='alternate')
    human = sorted({rows[rid]['component_id'] for rid in primary}, key=lambda c: (digest(['v6-split-v1', seed, c]), c))
    n = len(human)
    nd, nt = max(1, round(n*dev_fraction)), max(1, round(n*test_fraction))
    if n < nd+nt+1:
        raise ValueError('not enough independent human content families for train/dev/test')
    assignments = {c: 'dev' if i < nd else 'test' if i < nd+nt else 'train' for i, c in enumerate(human)}
    records = []
    for rid, r in sorted(rows.items()):
        split = assignments.get(r['component_id'], 'quarantine')
        human_target = rid in primary
        # Derived/self/synthetic never become human labels or held-out evaluation targets.
        eligible = human_target and split != 'quarantine'
        records.append({'record_id': rid, 'component_id': r['component_id'], 'split': split if eligible else 'quarantine',
                        'family_split': split, 'provenance': r['provenance'], 'human_target': eligible,
                        'chart_sha256': r['chart_sha256'], 'audio_sha256': r['audio_sha256'],
                        'source_sha256': r['source_sha256'], 'chart': r['chart'], 'locations': sorted(r['locations']),
                        'parents': r['review'].get('parents', []), 'beatmap_id':r.get('beatmap_id',''),
                        'revision_role':('primary' if eligible else 'alternate') if r['provenance']=='human' else 'not_human'})
    body = {'version': 2, 'inventory_sha256': inventory['inventory_sha256'], 'review_sha256': digest(review),
            'policy': {'seed': seed, 'dev_fraction': dev_fraction, 'test_fraction': test_fraction, 'human_only': True},
            'records': records, 'grouping_edges': edges, 'counts': {s: sum(r['split'] == s for r in records) for s in ('train','dev','test','quarantine')},
            'scope': 'chart source split only; feature/alignment and prior/checkpoint provenance gates remain separate'}
    frozen = {**body, 'manifest_sha256': digest(body)}
    verify_frozen(frozen)
    return frozen


def verify_frozen(frozen: dict) -> None:
    """Structural verification. Source review must separately be recomputed."""
    verify_digest(frozen,'manifest_sha256')
    if frozen.get('version')!=2:
        raise ValueError('unsupported frozen manifest version')
    policy=frozen['policy'];seed=policy['seed'];dv=policy['dev_fraction'];te=policy['test_fraction']
    if policy.get('human_only') is not True or type(seed) is not int or seed<0 or not (0<dv<1 and 0<te<1 and dv+te<1):
        raise ValueError('invalid split policy')
    rows={r['record_id']:r for r in frozen['records']}
    if len(rows)!=len(frozen['records']):raise ValueError('duplicate split record')
    parent={rid:rid for rid in rows}
    def find(k):
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    def union(a,b):
        if a not in rows or b not in rows:raise ValueError('unknown grouping or parent record')
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for e in frozen['grouping_edges']:
        if not isinstance(e.get('reason'),str) or not e['reason']:raise ValueError('invalid grouping edge')
        union(e['left'],e['right'])
    visiting=set();visited=set()
    seen={};active_revision=set();human_revision=set()
    def walk(rid):
        if rid in visiting:raise ValueError('cyclic provenance')
        if rid in visited:return
        visiting.add(rid);r=rows[rid]
        ps=r['parents']
        if not isinstance(ps,list) or len(set(ps))!=len(ps):raise ValueError('invalid parents')
        if r['provenance'] in ('derived','self') and not ps:raise ValueError('missing parent provenance')
        if r['provenance']=='human' and ps:raise ValueError('human cannot have derived parents')
        for p in ps:
            union(rid,p);walk(p)
        visiting.remove(rid);visited.add(rid)
    for rid,r in rows.items():
        if r['provenance'] not in ('human','derived','self','synthetic','exclude') or type(r['human_target']) is not bool:
            raise ValueError('invalid declared provenance or target flag')
        if r['split'] not in ('train','dev','test','quarantine') or r['family_split'] not in ('train','dev','test','quarantine'):
            raise ValueError('invalid split membership')
        if r['human_target']!=(r['split']!='quarantine') or (r['human_target'] and (r['provenance']!='human' or r['split']!=r['family_split'])):
            raise ValueError('invalid split membership')
        role=r['revision_role']
        if role!=('primary' if r['human_target'] else 'alternate' if r['provenance']=='human' else 'not_human'):
            raise ValueError('invalid revision role')
        bid=r['beatmap_id']
        if r['provenance']=='human' and bid.isdigit() and int(bid)>0:human_revision.add(bid)
        if r['human_target'] and bid.isdigit() and int(bid)>0:
            if bid in active_revision:raise ValueError('duplicate primary human BeatmapID')
            active_revision.add(bid)
        for key in ('source_sha256','chart_sha256','audio_sha256','beatmap_id'):
            val=r[key]
            if key=='beatmap_id' and not (val.isdigit() and int(val)>0):continue
            k=(key,val)
            if k in seen:union(rid,seen[k])
            else:seen[k]=rid
        walk(rid)
    if human_revision!=active_revision:raise ValueError("human revision group has no primary")
    groups=defaultdict(list)
    for rid in rows:groups[find(rid)].append(rid)
    for ids in groups.values():
        expected=digest(['v6-content-family-v1',sorted(ids)])
        if any(rows[i]['component_id']!=expected for i in ids) or len({rows[i]['family_split'] for i in ids})!=1:
            raise ValueError('inconsistent component graph or family split')
    human=sorted({r['component_id'] for r in rows.values() if r['human_target']},key=lambda c:(digest(['v6-split-v1',seed,c]),c))
    n=len(human);nd=max(1,round(n*dv));nt=max(1,round(n*te))
    if n<nd+nt+1:raise ValueError('not enough independent human families')
    expected={c:'dev' if i<nd else 'test' if i<nd+nt else 'train' for i,c in enumerate(human)}
    if any(r['family_split']!=expected.get(r['component_id'],'quarantine') for r in rows.values()):
        raise ValueError('manifest disagrees with deterministic split policy')
    counts={s:sum(r['split']==s for r in rows.values()) for s in ('train','dev','test','quarantine')}
    if counts!=frozen['counts'] or not all(counts[s] for s in ('train','dev','test')):
        raise ValueError('invalid or empty split counts')


def verify_reviewed_manifest(frozen: dict,inventory: dict,review: dict) -> None:
    """Rebuild the reviewed split rather than trust a self-digest."""
    verify_frozen(frozen)
    policy=frozen['policy']
    if freeze(inventory,review,seed=policy['seed'],dev_fraction=policy['dev_fraction'],test_fraction=policy['test_fraction'])!=frozen:
        raise ValueError('manifest differs from recomputed reviewed split')
