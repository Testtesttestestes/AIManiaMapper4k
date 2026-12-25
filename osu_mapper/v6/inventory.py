"""Read-only inventory of user-supplied local archives/folders. No downloader.

A Git LFS pointer is not a verified archive. The scanner records every input
and rejected chart; no implicit fallback to another audio file. It does not
assert that samples are human-authored or aligned: that needs separate review.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import unicodedata
import zipfile

from osu_mapper.hybrid.beatmap import parse_osu_mania, _split_sections, parse_hit_object, parse_timing_point
from osu_mapper.hybrid.data_checks import keysound_share, MAX_KEYSOUND_SHARE
from osu_mapper.hybrid.sources import is_lfs_pointer, AUDIO_EXTS
from .events import from_notes
from .identity import digest, sha256_bytes


def file_hash(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def normalized_name(s: str) -> str:
    s = unicodedata.normalize('NFKC', s).casefold()
    s = re.sub(r'[^\w]+', ' ', s)
    return ' '.join(s.split())


def audio_ref(wanted: str, names: list[str]) -> str:
    key = wanted.replace('\\', '/').strip().casefold()
    if not key or key in ('virtual', 'none', 'null'):
        raise ValueError('missing or virtual audio reference')
    exact = [n for n in names if n.replace('\\', '/').casefold() == key]
    basename = [n for n in names if n.replace('\\', '/').casefold().split('/')[-1] == key.split('/')[-1]]
    matches = exact or basename
    if len(matches) != 1 or Path(matches[0]).suffix.lower() not in AUDIO_EXTS:
        raise ValueError('missing or ambiguous exact audio reference')
    return matches[0]


def _inspect(source: str, source_hash: str, names: list[str], read, records: list, rejects: list) -> None:
    if len(set(names)) != len(names):
        raise ValueError('duplicate archive member name')
    cache = {}
    for name in sorted(names):
        if not name.lower().endswith('.osu'):
            continue
        try:
            raw = read(name)
            try:
                text = raw.decode('utf-8-sig')
            except UnicodeDecodeError:
                text = raw.decode('latin-1')
            chart = parse_osu_mania(text, keys=4)
            if chart is None:
                rejects.append({'source': source, 'chart': name, 'reason': 'not supported 4K mania', 'classification': 'excluded'})
                continue
            sections = _split_sections(text)
            if not math.isfinite(chart.overall_difficulty) or not math.isfinite(chart.hp_drain):
                raise ValueError('nonfinite chart difficulty')
            if not chart.notes or len(chart.notes) != len(sections.get('HitObjects', [])) or any(parse_hit_object(x, 4) is None for x in sections.get('HitObjects', [])):
                raise ValueError('empty or partially parsed chart')
            # Existing parser rounds/clamps or substitutes fields. A V6 target must not accept that silently.
            for line in sections.get('HitObjects', []):
                fields = line.split(',')
                x, t, typ = float(fields[0]), float(fields[2]), int(fields[3])
                if not 0 <= x < 512 or t != int(t) or not (typ & 1 or typ & 128) or (typ & 1 and typ & 128):
                    raise ValueError('unsupported hit object coordinates/type')
                if typ & 128:
                    end = float(fields[5].split(':')[0])
                    if end != int(end):
                        raise ValueError('fractional LN endpoint')
            if len(chart.timing_points) != len(sections.get('TimingPoints', [])) or any(parse_timing_point(x) is None for x in sections.get('TimingPoints', [])):
                raise ValueError('partially parsed timing points')
            if not chart.red_lines() or any(not math.isfinite(t.time) or not math.isfinite(t.beat_len) or t.meter < 1 or (t.uninherited and t.beat_len <= 0) for t in chart.timing_points):
                raise ValueError('missing or invalid timing point')
            if keysound_share(text) > MAX_KEYSOUND_SHARE:
                raise ValueError('keysounded chart without reliable single source audio')
            audio = audio_ref(chart.metadata.get('AudioFilename', ''), names)
            if audio not in cache:
                cache[audio] = sha256_bytes(read(audio))
            audio_hash = cache[audio]
            raw_hash = sha256_bytes(raw)
            note_hash = digest(chart.canonical_notes())
            # Validates exact intervals, lanes and duplicate occupancy without modifying source.
            from_notes(chart.notes, identity=raw_hash)
            meta = chart.metadata
            aliases = sorted({normalized_name(a) + '\x1f' + normalized_name(b)
                              for a in (meta.get('Artist', ''), meta.get('ArtistUnicode', ''))
                              for b in (meta.get('Title', ''), meta.get('TitleUnicode', '')) if a.strip() and b.strip()})
            # Raw note times and lane identities support same-pattern/mirror/rate grouping later.
            records.append({'record_id': digest(['v6-chart-v1', source_hash, audio_hash, raw_hash, name]),
                            'source': source, 'source_sha256': source_hash, 'chart': name,
                            'chart_sha256': raw_hash, 'notes_sha256': note_hash, 'audio': audio,
                            'audio_sha256': audio_hash, 'aliases': aliases,
                            'set_id': meta.get('BeatmapSetID', ''), 'notes': chart.canonical_notes(),
                            'timing': [t.as_tuple() for t in chart.timing_points], 'provenance': 'unknown'})
        except (ValueError, KeyError, IndexError, OSError, OverflowError, RuntimeError) as e:
            rejects.append({'source': source, 'chart': name, 'reason': str(e), 'classification': 'quarantine'})


def scan(root: Path) -> dict:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError('source root must be a local directory')
    records, rejects, sources = [], [], []
    paths = []
    for p in sorted(root.rglob('*')):
        if p.is_symlink():
            sources.append({'path': p.relative_to(root).as_posix(), 'kind': 'symlink', 'status': 'unresolved'})
        elif p.is_file() and p.resolve().is_relative_to(root):
            paths.append(p)
    archives = [p for p in paths if p.suffix.lower() == '.osz']
    folders = sorted({p.parent for p in paths if p.suffix.lower() == '.osu'})
    for p in archives:
        label = p.relative_to(root).as_posix()
        size = p.stat().st_size
        if is_lfs_pointer(p):
            sources.append({'path': label, 'kind': 'archive', 'status': 'lfs_pointer', 'size': size})
            continue
        try:
            h = file_hash(p)
            with zipfile.ZipFile(p) as z:
                names = [i.filename for i in z.infolist() if not i.is_dir()]
                _inspect(label, h, names, z.read, records, rejects)
            if file_hash(p) != h:
                raise ValueError('archive changed during scan')
            sources.append({'path': label, 'kind': 'archive', 'status': 'read', 'sha256': h, 'size': size})
        except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as e:
            records[:] = [r for r in records if r['source'] != label]
            sources.append({'path': label, 'kind': 'archive', 'status': 'unreadable', 'reason': str(e), 'size': size})
    for folder in folders:
        label = folder.relative_to(root).as_posix()
        try:
            files = {p.name: p for p in paths if p.parent == folder and p.suffix.lower() in (*AUDIO_EXTS, '.osu')}
            before = {n: file_hash(p) for n, p in files.items()}
            h = digest(before)
            _inspect(label, h, list(files), lambda n: files[n].read_bytes(), records, rejects)
            if before != {n: file_hash(p) for n, p in files.items()}:
                raise ValueError('folder changed during scan')
            sources.append({'path': label, 'kind': 'folder', 'status': 'read', 'sha256': h})
        except (OSError, ValueError, RuntimeError) as e:
            records[:] = [r for r in records if r['source'] != label]
            sources.append({'path': label, 'kind': 'folder', 'status': 'unreadable', 'reason': str(e)})
    # Do not silently interpret legacy text pointers (which may target unrelated folders).
    for p in paths:
        if p.suffix.lower() == '.txt' and p.parent == root:
            try:
                lines = p.read_text(encoding='utf-8-sig').splitlines()
                active = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith(('#', '//'))]
                # The tracked sources.example.txt is documentation, not a missing corpus.
                sources.append({'path': p.relative_to(root).as_posix(), 'kind': 'legacy_text',
                                'status': 'unresolved' if active else 'inactive_template', 'sha256': file_hash(p)})
            except (OSError, UnicodeError) as e:
                sources.append({'path': p.relative_to(root).as_posix(), 'kind': 'legacy_text', 'status': 'unreadable', 'reason': str(e)})
    body = {'version': 1, 'sources': sources, 'records': sorted(records, key=lambda r: (r['record_id'],r['source'])),
            'rejected': rejects, 'ready_for_review': bool(records) and all(s['status'] in ('read', 'inactive_template') for s in sources)}
    return {**body, 'inventory_sha256': digest(body)}
