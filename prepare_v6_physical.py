"""Resumable read-only corpus physical feature extraction (no model training)."""
import argparse, hashlib, io, json, os, pathlib, subprocess, tempfile, time, zipfile
import numpy as np
import soundfile as sf
from osu_mapper.v6.physical_cache import physical_features, CONFIG, FINE_SCHEMA, COARSE_SCHEMA
from osu_mapper.v6.artifacts import feature_cache_key, feature_schema_id, validate_feature_tensor
from osu_mapper.v6.identity import digest

def filehash(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def decode(raw,suffix,ffmpeg,tmpdir):
    try:
        x,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
        return x,sr,'libsndfile'
    except (RuntimeError,ValueError):
        with tempfile.TemporaryDirectory(dir=tmpdir) as d:
            src=pathlib.Path(d)/('audio'+suffix);dst=pathlib.Path(d)/'pcm.wav'
            src.write_bytes(raw)
            subprocess.run([ffmpeg,'-v','error','-nostdin','-i',str(src),'-map','0:a:0','-c:a','pcm_f32le',str(dst)],check=True,capture_output=True,timeout=300)
            x,sr=sf.read(dst,dtype='float32',always_2d=True)
        return x,sr,'ffmpeg_native_pcm'
def fingerprint(x,sr,ffmpeg):
    p=subprocess.run([ffmpeg,'-v','error','-nostdin','-f','f32le','-ar',str(sr),'-ac',str(x.shape[1]),'-i','pipe:0','-f','chromaprint','-fp_format','raw','pipe:1'],input=np.ascontiguousarray(x,dtype='<f4').tobytes(),capture_output=True,check=True,timeout=180)
    return np.frombuffer(p.stdout,dtype='<u4')
def write_json(path,d):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False),encoding='utf8');tmp.replace(path)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inventory',type=pathlib.Path,required=True)
    p.add_argument('--root',type=pathlib.Path,required=True)
    p.add_argument('--output',type=pathlib.Path,required=True)
    p.add_argument('--ffmpeg',required=True)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    inv=json.loads(a.inventory.read_text(encoding='utf8'));a.output.mkdir(exist_ok=True,parents=True)
    identities={}
    for r in inv['records']:identities.setdefault(r['audio_sha256'],[]).append(r)
    package=pathlib.Path(__file__).parent/'osu_mapper'/'v6'
    producer=digest({k:filehash(package/k) for k in ['physical_cache.py','resampling.py','artifacts.py','identity.py']})
    config={**CONFIG,'libsndfile':sf.__libsndfile_version__,'soundfile':sf.__version__,'numpy':np.__version__,'ffmpeg_sha256':filehash(a.ffmpeg),'audio_duration':'native_sample_count_rational','fingerprint':'chromaprint raw default algorithm 1','runner_sha256':filehash(__file__)}
    keys={'fine_schema':feature_schema_id(FINE_SCHEMA),'coarse_schema':feature_schema_id(COARSE_SCHEMA)}
    write_json(a.output/'schema.json',{'config':config,'producer_sha256':producer,**keys,'fine':FINE_SCHEMA,'coarse':COARSE_SCHEMA,'inventory_sha256':inv['inventory_sha256']})
    for i,(h,rs) in enumerate(sorted(identities.items()),1):
        if a.limit and i>a.limit:break
        cache_key=feature_cache_key(audio_sha256=h,producer_sha256=producer,schema=COARSE_SCHEMA,config={**config,**keys},encoder_weights={})
        target=a.output/(cache_key+'.npz'); meta=a.output/(cache_key+'.json')
        if target.exists() and meta.exists():continue
        row={'audio_sha256':h,'cache_key':cache_key,'scope':'physical features only, not eligible for training until reviewed split','records':[]}
        try:
            r=rs[0]
            with zipfile.ZipFile(a.root/r['source']) as z: raw=z.read(r['audio'])
            if hashlib.sha256(raw).hexdigest()!=h:raise ValueError('encoded audio hash mismatch')
            x,sr,decoder=decode(raw,pathlib.Path(r['audio']).suffix,a.ffmpeg,a.output)
            if x.shape[1] not in (1,2):raise ValueError('native source not mono/stereo')
            f,c=physical_features(x,sr)
            fp=fingerprint(x,sr,a.ffmpeg)
            row.update(sample_rate=sr,native_samples=len(x),channels=x.shape[1],decoder=decoder,duration_ms=len(x)*1000/sr,fine_frames=len(f),coarse_frames=len(c),fingerprint_frames=len(fp),peak=float(np.max(np.abs(x))),rms=float(np.sqrt(np.mean(x*x,dtype=np.float64))))
            for r in rs:
                # A tap is a point in [0,duration); a release at duration is permitted.
                bad=sum(n[0]*sr>=len(x)*1000 or (n[3] and n[2]*sr>len(x)*1000) for n in r['notes'])
                row['records'].append({'record_id':r['record_id'],'notes':len(r['notes']),'out_of_audio':bad,'last_event_ms':max(n[2] for n in r['notes'])})
            tmp=target.with_suffix('.tmp')
            with tmp.open('wb') as out:np.savez(out,fine=f,coarse=c,fingerprint=fp)
            # Structural round-trip and content hash before publication.
            with np.load(tmp,allow_pickle=False) as dat:
                validate_feature_tensor(dat['fine'],FINE_SCHEMA,schema_id=keys['fine_schema'])
                validate_feature_tensor(dat['coarse'],COARSE_SCHEMA,schema_id=keys['coarse_schema'])
                if not np.array_equal(dat['fingerprint'],fp):raise ValueError('fingerprint roundtrip mismatch')
            row['cache_sha256']=filehash(tmp);row['status']='ready_physical';tmp.replace(target)
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as e:
            row.update(status='quarantine',error=str(e))
        write_json(meta,row)
        if i%10==0 or i==1:print(i,'/',len(identities),row['status'],flush=True)
if __name__=='__main__':main()
