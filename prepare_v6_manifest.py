#!/usr/bin/env python3
"""Inventory local inputs, freeze reviewed split, or verify its integrity.

Never downloads source content, modifies inputs, or overwrites a manifest.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
import sys

from osu_mapper.v6.inventory import scan
from osu_mapper.v6.identity import digest
from osu_mapper.v6.split import freeze, verify_frozen, verify_digest


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def write_new(path: Path, obj: dict) -> None:
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    # Write complete contents first, then atomically publish without overwrite.
    # Hard link is within the destination directory/volume.
    fd, name = tempfile.mkstemp(prefix='.v6-manifest-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    inventory = sub.add_parser('inventory')
    inventory.add_argument('--input', type=Path, required=True)
    inventory.add_argument('--output', type=Path, required=True)
    review = sub.add_parser('review-template')
    review.add_argument('--inventory', type=Path, required=True)
    review.add_argument('--output', type=Path, required=True)
    split = sub.add_parser('freeze')
    split.add_argument('--inventory', type=Path, required=True)
    split.add_argument('--review', type=Path, required=True)
    split.add_argument('--output', type=Path, required=True)
    split.add_argument('--seed', type=int, default=42)
    split.add_argument('--dev-fraction', type=float, default=.1)
    split.add_argument('--test-fraction', type=float, default=.1)
    check = sub.add_parser('verify')
    check.add_argument('--manifest', type=Path, required=True)
    check.add_argument('--inventory', type=Path)
    check.add_argument('--review', type=Path)
    check.add_argument('--input', type=Path, help='rescan actual local inputs and verify inventory content')
    args = ap.parse_args(argv)
    try:
        if args.command == 'inventory':
            if args.output.resolve().is_relative_to(args.input.resolve()):
                raise ValueError('inventory output must be outside source tree')
            result = scan(args.input)
            write_new(args.output, result)
            statuses = sorted({s['status'] for s in result['sources']})
            print(json.dumps({'inventory_sha256': result['inventory_sha256'], 'records': len(result['records']),
                              'sources': len(result['sources']), 'source_status': {s: sum(x['status'] == s for x in result['sources']) for s in statuses},
                              'rejected': len(result['rejected']), 'ready_for_review': result['ready_for_review']}))
            return 0 if result['ready_for_review'] else 2
        if args.command == 'review-template':
            inv = read_json(args.inventory)
            verify_digest(inv, 'inventory_sha256')
            if inv.get('version')!=2 or not inv['ready_for_review']:
                raise ValueError('incomplete inventory; resolve unreadable inputs first')
            decisions = {r['record_id']: {'kind': 'unreviewed', 'evidence': '', 'parents': [], 'families': [],
                                          'chart': r['chart'], 'source': r['source'], 'beatmap_id':r.get('beatmap_id',''), 'revision_role':'unreviewed'} for r in inv['records']}
            result = {'inventory_sha256': inv['inventory_sha256'], 'family_review_complete': False, 'evidence': '',
                      'rejections_sha256': None, 'expected_rejections_sha256': digest(inv['rejected']), 'decisions': decisions}
            write_new(args.output, result)
            print(json.dumps({'unreviewed_records': len(decisions), 'rejections': len(inv['rejected'])}))
            return 0
        if args.command == 'freeze':
            result = freeze(read_json(args.inventory), read_json(args.review), seed=args.seed,
                            dev_fraction=args.dev_fraction, test_fraction=args.test_fraction)
            write_new(args.output, result)
        else:
            result = read_json(args.manifest)
            verify_frozen(result)
            if args.input and not args.inventory:
                raise ValueError('input rescan requires inventory and review')
            if bool(args.inventory) != bool(args.review):
                raise ValueError('provide both inventory and review to rebuild and verify provenance')
            if args.inventory:
                policy = result['policy']
                inventory_obj = read_json(args.inventory)
                if args.input and scan(args.input)['inventory_sha256'] != inventory_obj['inventory_sha256']:
                    raise ValueError('actual local input differs from reviewed inventory')
                expected = freeze(inventory_obj, read_json(args.review), seed=policy['seed'],
                                  dev_fraction=policy['dev_fraction'], test_fraction=policy['test_fraction'])
                if expected != result:
                    raise ValueError('manifest differs from recomputed reviewed split')
        print(json.dumps({'manifest_sha256': result['manifest_sha256'], 'counts': result['counts'],
                          'verified_scope': ('reviewed_inventory_rescanned' if args.input else 'reviewed_inventory' if args.inventory else 'structural_only') if args.command=='verify' else 'reviewed_inventory'}))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f'V6 G0: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
