"""Synthetic structural/provenance fixtures; no protected audio is downloaded or rendered."""
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
import zipfile

from osu_mapper.hybrid.beatmap import ManiaMap, Note, RawTimingPoint, map_to_osu_text, parse_osu_mania
from osu_mapper.v6.events import Event, from_notes, to_notes, onset_groups, window, occupancy_boundaries, replace_events
from osu_mapper.v6.identity import sample_seed, digest
from osu_mapper.v6.artifacts import feature_schema_id, feature_cache_key, verify_training_lineage
from osu_mapper.v6.inventory import scan, audio_ref
from osu_mapper.v6.split import freeze, verify_frozen

REPO = Path(__file__).resolve().parents[1]


def chart(n=0, *, audio='recording.wav', notes=None, title=None):
    return map_to_osu_text(ManiaMap(notes=notes or [Note(100+n*3, n%4, 100+n*3), Note(200+n*7, (n+1)%4, 201+n*7, True)],
                                    timing_points=[RawTimingPoint(12.125, 333.333, 3), RawTimingPoint(1500, 250, 7)],
                                    metadata={'Title': title or f'Fixture {n}', 'Artist': f'Creator {n}', 'AudioFilename': audio}))


def archive(path, text, audio=b'test source identity only', **extra):
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('a.osu', text)
        z.writestr('recording.wav', audio)
        for k, v in extra.items():
            z.writestr(k, v)


def review(inv, overrides=None):
    return {'inventory_sha256': inv['inventory_sha256'], 'family_review_complete': True,
            'evidence': 'synthetic fixture with known provenance; not actual corpus', 'rejections_sha256': digest(inv['rejected']),
            'decisions': {r['record_id']: {'kind': 'human', 'evidence': 'authored test fixture', **(overrides or {}).get(r['chart_sha256'], {})} for r in inv['records']}}


class TestExactEvents(unittest.TestCase):
    def test_micro_onsets_and_carry(self):
        notes = [Note(8,0,9,True), Note(8,1,8), Note(9,0,9), Note(9,2,22,True), Note(10,3,10)]
        ev = from_notes(notes, identity='test')
        self.assertEqual(to_notes(ev), sorted(notes))
        groups = onset_groups(ev)
        self.assertEqual([(g.start_ms,g.lane_mask,g.ln_mask) for g in groups], [(8,3,1),(9,5,4),(10,8,0)])
        a, b = window(ev,0,10,song_end_ms=25), window(ev,10,25,song_end_ms=25)
        self.assertEqual(a.carry_out,b.carry_in)
        self.assertEqual([e for w in (a,b) for g in w.onsets for e in g.events],list(ev))
        self.assertEqual(len([e for w in (a,b) for e in w.releases]),2)
        self.assertFalse(a.eos); self.assertTrue(b.eos)
        fwd = occupancy_boundaries(ev)
        self.assertEqual([k for t,k,_ in fwd if t == 9],['release','onset','onset'])
        self.assertEqual(occupancy_boundaries(ev,reverse=True),tuple(reversed(fwd)))

    def test_boundary_and_silence(self):
        ev = from_notes([Note(2,0,10,True),Note(10,0,20,True)], identity='x')
        a,b = window(ev,0,10,song_end_ms=20),window(ev,10,20,song_end_ms=20)
        self.assertFalse(a.releases); self.assertFalse(a.carry_out); self.assertFalse(b.carry_in)
        self.assertEqual([e.end_ms for e in b.releases],[10,20])
        empty = window([],0,100,song_end_ms=200)
        self.assertEqual(empty.onsets,()); self.assertFalse(empty.eos)

    def test_invalid_and_lock(self):
        for args in [(1,0,1,'ln','a'), (1,4,1,'tap','a'), (1.2,0,1,'tap','a'),(-1,0,-1,'tap','a'),(1,0,2,'tap','a')]:
            with self.assertRaises(ValueError): Event(*args)
        for notes in [[Note(1,0,5,True),Note(4,0,4)], [Note(1,0,1),Note(1,0,1)]]:
            with self.assertRaises(ValueError): from_notes(notes,identity='invalid')
        ev = from_notes([Note(1,0,1)], identity='locked', locked=True)
        with self.assertRaises(ValueError): replace_events(ev,[])
        with self.assertRaises(ValueError): replace_events(ev,[Event(2,0,2,'tap',ev[0].event_id,True)])
        self.assertEqual(replace_events(ev,ev),ev)
        with self.assertRaises(ValueError): window(ev,0,1,song_end_ms=1)

    def test_200_exact_random_valid_charts(self):
        rng = random.Random(17)
        for case in range(200):
            notes=[]
            for lane in range(4):
                t=0
                for _ in range(rng.randrange(1,30)):
                    t += rng.choice([1,2,7,9,10,37,500])
                    duration = rng.choice([0,0,1,9,60,311])
                    notes.append(Note(t,lane,t+duration,duration>0)); t += duration
            rng.shuffle(notes)
            ev = from_notes(notes,identity=str(case))
            self.assertEqual(to_notes(ev),sorted(notes))
            self.assertEqual(ev,from_notes(list(reversed(notes)),identity=str(case)))
            end=max(e.end_ms for e in ev)+1
            crops=[window(ev,i,min(i+37,end),song_end_ms=end) for i in range(0,end,37)]
            self.assertEqual([e for w in crops for g in w.onsets for e in g.events],list(ev))
            self.assertCountEqual([e for w in crops for e in w.releases],[e for e in ev if e.kind == 'ln'])
            for a,b in zip(crops,crops[1:]): self.assertEqual(a.carry_out,b.carry_in)


class TestManifest(unittest.TestCase):
    def test_comment_only_legacy_template_is_not_a_missing_source(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); archive(p/'real.osz',chart(1))
            pointer=p/'sources.example.txt'; pointer.write_text('# example\n// disabled\n',encoding='utf-8')
            inv=scan(p);self.assertTrue(inv['ready_for_review'])
            self.assertEqual(next(x for x in inv['sources'] if x['kind']=='legacy_text')['status'],'inactive_template')
            pointer.write_text('F:/local-user-data\n',encoding='utf-8')
            inv=scan(p);self.assertFalse(inv['ready_for_review'])
            self.assertEqual(next(x for x in inv['sources'] if x['kind']=='legacy_text')['status'],'unresolved')

    def test_exact_hashes_and_relocation(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            archive(root/'a.osz',chart(1))
            a=scan(root); (root/'a.osz').rename(root/'renamed.osz'); b=scan(root)
            self.assertEqual(a['records'][0]['record_id'],b['records'][0]['record_id'])
            self.assertEqual(a['records'][0]['audio_sha256'],b['records'][0]['audio_sha256'])
            archive(root/'renamed.osz',chart(1),audio=b'different source bytes')
            c=scan(root)
            self.assertNotEqual(b['records'][0]['audio_sha256'],c['records'][0]['audio_sha256'])
            self.assertNotEqual(b['records'][0]['record_id'],c['records'][0]['record_id'])
            self.assertEqual(b['records'][0]['notes_sha256'],c['records'][0]['notes_sha256'])

    def test_no_guess_and_pointer(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); archive(p/'bad.osz',chart(1,audio='missing.wav'))
            (p/'pointer.osz').write_text('version https://git-lfs.github.com/spec/v1\noid sha256:'+'1'*64+'\nsize 125\n')
            inv=scan(p)
            self.assertFalse(inv['ready_for_review']); self.assertEqual(inv['records'],[])
            self.assertTrue(any(x['status']=='lfs_pointer' for x in inv['sources']))
            self.assertTrue(any(x['classification']=='quarantine' for x in inv['rejected']))
            with self.assertRaises(ValueError): freeze(inv,review(inv))
        with self.assertRaises(ValueError): audio_ref('a.wav',['dir/a.wav','else/A.wav'])
        self.assertEqual(audio_ref('dir/a.wav',['dir/a.wav','else/A.wav']),'dir/a.wav')

    def test_duplicate_rate_alias_and_provenance_split(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); notes=[Note(i*i+50,i%4,i*i+50) for i in range(60)]
            rate=[Note(n.start*2+71,3-n.col,n.end*2+71,n.ln) for n in notes]
            archive(p/'first.osz',chart(1,notes=notes),audio=b'one')
            archive(p/'rate.osz',chart(2,notes=rate),audio=b'two')
            archive(p/'sameaudio.osz',chart(3),audio=b'one')
            archive(p/'derived.osz',chart(4),audio=b'derived')
            for i in range(5,11): archive(p/f'{i}.osz',chart(i),audio=f'audio {i}'.encode())
            inv=scan(p); rev=review(inv)
            ids={r['source']:r['record_id'] for r in inv['records']}
            rev['decisions'][ids['derived.osz']]={'kind':'derived','evidence':'fixture derived','parents':[ids['first.osz']]}
            frozen=freeze(inv,rev)
            verify_frozen(frozen); self.assertEqual(frozen,freeze(inv,rev))
            training=[r['record_id'] for r in frozen['records'] if r['split']=='train']
            held=[r['record_id'] for r in frozen['records'] if r['split']=='test']
            art={'artifact_sha256':'f'*64,'manifest_sha256':frozen['manifest_sha256'],'training_record_ids':training}
            verify_training_lineage(art,frozen,inventory=inv,review=rev)
            with self.assertRaises(ValueError): verify_training_lineage({**art,'training_record_ids':training+held},frozen,inventory=inv,review=rev)
            by={r['locations'][0]:r for r in frozen['records']}
            self.assertEqual(len({by[k]['component_id'] for k in ('first.osz','rate.osz','sameaudio.osz','derived.osz')}),1)
            self.assertEqual(by['derived.osz']['split'],'quarantine');self.assertFalse(by['derived.osz']['human_target'])
            self.assertTrue(all(frozen['counts'][s]>0 for s in ('train','dev','test')))
            broken=json.loads(json.dumps(frozen)); broken['records'][0]['split']='other'
            with self.assertRaises(ValueError): verify_frozen(broken)
            rev['decisions'][ids['derived.osz']]['parents']=[ids['derived.osz']]
            with self.assertRaises(ValueError): freeze(inv,rev)

    def test_missing_review_and_cycle(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            for i in range(4): archive(p/f'{i}.osz',chart(i),audio=str(i).encode())
            inv=scan(p); rev=review(inv); keys=list(rev['decisions'])
            rev['decisions'].pop(keys[0])
            with self.assertRaises(ValueError): freeze(inv,rev)
            rev=review(inv)
            for a,b in [(0,1),(1,0)]:rev['decisions'][keys[a]]={'kind':'derived','evidence':'cycle','parents':[keys[b]]}
            with self.assertRaises(ValueError): freeze(inv,rev)

    def test_cli_no_overwrite_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); src=root/'source';src.mkdir()
            for i in range(5):archive(src/f'{i}.osz',chart(i),audio=str(i).encode())
            inv=root/'inventory.json'; rev=root/'review.json'; frozen=root/'frozen.json'
            def run(*args,code=0):
                p=subprocess.run([sys.executable,str(REPO/'prepare_v6_manifest.py'),*map(str,args)],capture_output=True,text=True)
                self.assertEqual(p.returncode,code,p.stdout+p.stderr)
                return p
            run('inventory','--input',src,'--output',inv)
            rev.write_text(json.dumps(review(json.loads(inv.read_text()))),encoding='utf-8')
            run('freeze','--inventory',inv,'--review',rev,'--output',frozen)
            run('verify','--manifest',frozen,'--inventory',inv,'--review',rev)
            run('verify','--manifest',frozen,'--inventory',inv,'--review',rev,'--input',src)
            template=root/'template.json'
            run('review-template','--inventory',inv,'--output',template)
            run('freeze','--inventory',inv,'--review',template,'--output',root/'invalid.json',code=2)
            archive(src/'0.osz',chart(0),audio=b'changed')
            run('verify','--manifest',frozen,'--inventory',inv,'--review',rev,'--input',src,code=2)
            before=frozen.read_bytes()
            run('freeze','--inventory',inv,'--review',rev,'--output',frozen,code=2)
            self.assertEqual(before,frozen.read_bytes())


class TestCache(unittest.TestCase):
    def test_schema_order_and_content_positive_negative(self):
        columns=[{'name':'source','start':0,'width':2,'frame_ms':10,'units':'features','role':'feature','dtype':'float32','availability_mask':'known','padding_mask':'physical'},
                 {'name':'known','start':2,'width':1,'frame_ms':10,'units':'bool','role':'availability_mask','dtype':'bool'},
                 {'name':'physical','start':3,'width':1,'frame_ms':10,'units':'bool','role':'padding_mask','dtype':'bool'}]
        key=lambda **kw:feature_cache_key(**{'audio_sha256':'a'*64,'producer_sha256':'b'*64,'schema':columns,'config':{'sample_rate':24000},'encoder_weights':{'encoder':'c'*64},**kw})
        self.assertNotEqual(key(),key(audio_sha256='e'*64))
        self.assertNotEqual(key(),key(producer_sha256='e'*64))
        self.assertNotEqual(key(),key(encoder_weights={'encoder':'e'*64}))
        self.assertNotEqual(key(),key(config={'sample_rate':48000}))
        reversed_columns=[{**columns[1],'start':0},{**columns[0],'start':1},columns[2]]
        self.assertNotEqual(key(),key(schema=reversed_columns))
        with self.assertRaises(ValueError):feature_schema_id(columns[::-1])
        with self.assertRaises(ValueError):feature_schema_id([columns[0]])


class TestSeed(unittest.TestCase):
    def test_old_collision_and_independent_streams(self):
        self.assertNotEqual(sample_seed(42,1,7919),sample_seed(42,2,0))
        seeds={sample_seed(42,e,i) for e in range(6) for i in range(16000)}
        self.assertEqual(len(seeds),96000)
        self.assertNotEqual(sample_seed(42,1,0,stream='a'),sample_seed(42,1,0,stream='b'))
        self.assertNotEqual(sample_seed(42,1,0,rank=1),sample_seed(42,1,0))
        self.assertEqual(sample_seed(42,1,0),sample_seed(42,1,0))
        with self.assertRaises(ValueError): sample_seed(42,-1,0)


if __name__ == '__main__': unittest.main()
