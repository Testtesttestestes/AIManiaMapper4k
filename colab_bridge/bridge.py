"""V6 local <-> private Drive transfer. No network unless relay --allow-upload.
Only authorised encoded audio + numeric features, never chart data or credentials."""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib as P, re, shutil, subprocess, tempfile, time, zipfile
import numpy as np

HERE=P.Path(__file__).resolve().parent
LAB=HERE.parent
HEX=re.compile(r"^[0-9a-f]{64}$")
def sha(b): return hashlib.sha256(b).hexdigest()
def filehash(p):
    with open(p,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def digest(x): return sha(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
def load(p): return json.loads(P.Path(p).read_text(encoding="utf-8"))
def save(p, data):
    p=P.Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+".partial");t.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8"); os.replace(t,p)
def checked_hash(x):
    if not isinstance(x,str) or not HEX.fullmatch(x): raise ValueError("invalid digest")
    return x
def safe_source(root,rel):
    root=root.resolve(); p=(root/rel).resolve()
    if not p.is_relative_to(root): raise ValueError("source escapes corpus")
    return p
def atomic_copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True); t=dst.with_name(dst.name+".partial");shutil.copyfile(src,t);os.replace(t,dst)
_CONTEXT={}
def read_context(exp):
    exp=exp.resolve(); stamp=(exp/"inventory-v2.json").stat().st_mtime_ns,(exp/"stem-cache-v1").stat().st_mtime_ns,(exp/"physical-cache-v1").stat().st_mtime_ns
    cached=_CONTEXT.get(exp)
    if cached and cached[0]==stamp:return cached[1]
    inv=load(exp/"inventory-v2.json")
    ph={x["audio_sha256"]:x for f in (exp/"physical-cache-v1").glob("*.json") if f.name!="schema.json" for x in [load(f)] if x["status"]=="ready_physical"}
    st=exp/"stem-cache-v1"; schema=load(st/"schema.json")
    done={x["audio_sha256"]:x for f in st.glob("*.json") if f.name!="schema.json" for x in [load(f)] if x["status"]=="ready_stems" and (st/(x["key"]+".npz")).is_file()}
    rows={}
    for x in inv["records"]: rows.setdefault(x["audio_sha256"],{k:x[k] for k in ("source","audio","audio_sha256")})
    if set(rows)!=set(ph) or schema["inventory_sha256"]!=inv["inventory_sha256"]: raise ValueError("inventory/physical/schema mismatch")
    value=inv["inventory_sha256"], rows, ph, done, schema
    _CONTEXT[exp]=(stamp,value)
    return value
def spool_dirs(spool):
    for name in ("in","out","accepted","reports","cloud-cache"): (spool/name).mkdir(parents=True,exist_ok=True)
def source_bundle(spool,exp,lab):
    raw=exp/"run-source-v1"; files={}
    for name in ("osu_mapper/__init__.py","osu_mapper/v6/__init__.py","osu_mapper/v6/split.py","osu_mapper/hybrid/__init__.py","osu_mapper/hybrid/beatmap.py","osu_mapper/hybrid/rate_groups.py","osu_mapper/hybrid/params.py","osu_mapper/hybrid/renderer.py","osu_mapper/hybrid/solver.py"):
        files[name]=lab/name
    for name in ("prepare_v6_stems.py","prepare_v6_physical.py","osu_mapper/v6/physical_cache.py","osu_mapper/v6/resampling.py","osu_mapper/v6/artifacts.py","osu_mapper/v6/identity.py"):
        files[name]=raw/name
    for name in ("bridge.py","worker.py"): files[name]=HERE/name
    hashes={k:filehash(v) for k,v in files.items()}
    dst=spool/"source-bundle.zip"; t=dst.with_suffix(".partial")
    with zipfile.ZipFile(t,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(files.items()): z.write(v,k)
        z.writestr("source-hashes.json",json.dumps(hashes,sort_keys=True))
    os.replace(t,dst)
    return filehash(dst)
def stage(spool,exp,root,*,limit=8,pilot=False):
    if limit<1 or limit>100:raise ValueError("limit must be 1..100")
    spool_dirs(spool)
    inv,rows,ph,done,schema=read_context(exp)
    approval=load(spool/"reports"/"approved-runtime.json") if (spool/"reports"/"approved-runtime.json").is_file() else None
    if not pilot and approval is None: raise ValueError("run and review pilot before staging production")
    accepted={x["audio_sha256"] for f in (spool/"accepted").glob("*.json") for x in [load(f)] if x["mode"]=="production"}
    if pilot: ids=[min(done,key=lambda h:abs(ph[h]["duration_ms"]-120000))]
    else: ids=sorted(set(rows)-set(done)-accepted)
    pending=set()
    for f in (spool/"in").glob("*.zip"):
        if (spool/"accepted"/(f.stem+".json")).is_file(): continue
        with zipfile.ZipFile(f) as z: pending.add(json.loads(z.read("job.json"))["audio_sha256"])
    n=0
    for h in ids:
        if h in pending or (pilot and (spool/"reports"/"pilot.json").exists()): continue
        checked_hash(h); row=rows[h]; a=ph[h]
        suffix=P.Path(row["audio"]).suffix.lower()
        if suffix not in (".mp3",".ogg",".wav",".flac",".m4a",".aac",".opus",".wma"): raise ValueError("unsupported source suffix")
        with zipfile.ZipFile(safe_source(root,row["source"])) as z: raw=z.read(row["audio"])
        if sha(raw)!=h: raise ValueError("source audio hash changed")
        job={"version":1,"mode":"pilot" if pilot else "production","audio_sha256":h,"suffix":suffix,
             "inventory_sha256":inv,"native_samples":a["native_samples"],"sample_rate":a["sample_rate"],"channels":a["channels"],
             "fine_frames":a["fine_frames"],"coarse_frames":a["coarse_frames"],"config":schema["config"],
             "required_runtime":None if pilot else approval["runtime_id"]}
        jid=digest(job); dst=spool/"in"/(jid+".zip")
        if dst.exists(): continue
        tmp=dst.with_suffix(".partial")
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_STORED) as z:
            z.writestr("job.json",json.dumps(job,sort_keys=True));z.writestr("audio"+suffix,raw)
        os.replace(tmp,dst);n+=1
        if n>=limit:break
    print("staged",n,"pending",len(pending)+n,"mode","pilot" if pilot else "production",flush=True)
    return n
def read_job(p):
    with zipfile.ZipFile(p) as z:
        j=json.loads(z.read("job.json")); checked_hash(j["audio_sha256"])
        name="audio"+j["suffix"]
        if j["suffix"] not in (".mp3",".ogg",".wav",".flac",".m4a",".aac",".opus",".wma") or set(z.namelist())!={"job.json",name}: raise ValueError("unexpected job members")
        raw=z.read(name)
    if sha(raw)!=j["audio_sha256"] or digest(j)!=p.stem: raise ValueError("job hash mismatch")
    return j,raw
def validate_numeric(npz,j):
    with np.load(npz,allow_pickle=False) as dat:
        if set(dat.files)!={"fine","coarse"}: raise ValueError("unexpected feature keys")
        for name,n,w in (("fine",j["fine_frames"],12),("coarse",j["coarse_frames"],67)):
            a=dat[name]
            if a.shape!=(n,4,w) or a.dtype!=np.float32 or not np.isfinite(a).all(): raise ValueError("bad shape/dtype/finite")
            idx=5 if name=="fine" else 6
            scale=1 if name=="fine" else 10
            cover=np.clip((j["native_samples"]*1000/j["sample_rate"]-scale*np.arange(n))/scale,0,1)
            if not np.allclose(a[:,:,idx],cover[:,None],rtol=0,atol=1e-6):raise ValueError("native coverage mismatch")
            if not np.all(a[:,:,0]==1):raise ValueError("invalid physical mask")
    return True
def compare_pilot(local,remote):
    result={}
    with np.load(local,allow_pickle=False) as a,np.load(remote,allow_pickle=False) as b:
        for name in ("fine","coarse"):
            x,y=a[name],b[name]
            if x.shape!=y.shape: raise ValueError("pilot shape mismatch")
            masks=5 if name=="fine" else 7
            d=np.abs(x-y)
            result[name]={"mask_and_coverage_max_abs":float(d[:,:,:masks].max()),"feature_mae_per_column":d[:,:,masks:].mean(axis=(0,1),dtype=np.float64).tolist(),
                          "feature_p99_per_column":np.quantile(d[:,:,masks:],.99,axis=(0,1)).tolist(),
                          "feature_max_per_column":d[:,:,masks:].max(axis=(0,1)).tolist()}
    return result
def collect(spool,exp):
    spool_dirs(spool)
    inv,rows,ph,done,schema=read_context(exp); accepted=0
    for result in sorted((spool/"out").glob("*.zip")):
        jid=checked_hash(result.stem); marker=spool/"accepted"/(jid+".json")
        if marker.is_file(): continue
        inputp=spool/"in"/(jid+".zip")
        if not inputp.is_file(): raise ValueError("unknown result job")
        j,_=read_job(inputp)
        if j["inventory_sha256"]!=inv or j["config"]!=schema["config"] or j["audio_sha256"] not in rows: raise ValueError("job not in local inventory")
        with tempfile.TemporaryDirectory(dir=spool) as d,zipfile.ZipFile(result) as z:
            if set(z.namelist())!={"result.json","features.npz"}: raise ValueError("unexpected result members")
            m=json.loads(z.read("result.json"))
            if m["job_id"]!=jid or m["audio_sha256"]!=j["audio_sha256"] or m["config"]!=j["config"] or m["runtime_id"]!=digest(m["runtime"]): raise ValueError("result provenance mismatch")
            if j["mode"]=="production" and m["runtime_id"]!=j["required_runtime"]:raise ValueError("runtime not approved")
            if m["native_samples"]!=j["native_samples"] or m["sample_rate"]!=j["sample_rate"] or m["channels"]!=j["channels"]:raise ValueError("native duration mismatch")
            feature=P.Path(d)/"features.npz"
            with z.open("features.npz") as f,feature.open("wb") as w:shutil.copyfileobj(f,w)
            if filehash(feature)!=m["cache_sha256"]:raise ValueError("result SHA-256 mismatch")
            validate_numeric(feature,j)
            h=j["audio_sha256"]
            if j["mode"]=="pilot":
                local=exp/"stem-cache-v1"/(done[h]["key"]+".npz")
                report={"job_id":jid,"audio_sha256":h,"runtime":m["runtime"],"runtime_id":m["runtime_id"],"comparison":compare_pilot(local,feature),"local_residual":done[h]["relative_mix_residual"],"cloud_residual":m["relative_mix_residual"],"cloud_seconds":m["seconds"]}
                save(spool/"reports"/"pilot.json",report)
            else:
                key=digest([h,j["config"],m["runtime_id"],"colab-stems-v1"])
                target=spool/"cloud-cache"/(key+".npz")
                atomic_copy(feature,target); save(target.with_suffix(".json"),{**m,"key":key,"status":"ready_stems_colab","fine_frames":j["fine_frames"],"frames":j["coarse_frames"],"duration_ms":j["native_samples"]*1000/j["sample_rate"],"scope":"separate cloud cache; not automatically merged"})
            save(marker,{"job_id":jid,"audio_sha256":h,"mode":j["mode"],"result_sha256":filehash(result),"runtime_id":m["runtime_id"]})
            accepted+=1
    print("collected",accepted,flush=True)
    return accepted
def rclone(exe,*args): subprocess.run([exe,*map(str,args)],check=True)
def relay(a):
    if a.cleanup_local and not a.cleanup_remote:raise ValueError("local cleanup requires remote cleanup")
    if not a.allow_upload: raise ValueError("explicit --allow-upload required; sends authorised audio to private Drive")
    if not re.fullmatch(r"[A-Za-z0-9_-]+:[A-Za-z0-9_ /-]+",a.remote) or ".." in a.remote or a.remote.endswith(":"):raise ValueError("choose a dedicated private remote folder")
    root=a.remote.rstrip("/");spool_dirs(a.spool)
    bundle=a.spool/"source-bundle.zip"
    if not bundle.exists():source_bundle(a.spool,a.exp,LAB)
    rclone(a.rclone,"mkdir",root+"/in");rclone(a.rclone,"mkdir",root+"/out")
    rclone(a.rclone,"copyto",bundle,root+"/source-bundle.zip")
    # Transfer only explicitly staged job files. No whole-disk access, no public sharing.
    end=time.monotonic()+a.minutes*60
    while time.monotonic()<end:
        rclone(a.rclone,"copy",root+"/out",a.spool/"out","--include","*.zip")
        collect(a.spool,a.exp)
        if a.cleanup_remote:
            # Explicit opt-in; remove only acknowledged files belonging to this spool.
            for f in (a.spool/"accepted").glob("*.json"):
                jid=checked_hash(f.stem); marker=load(f)
                if marker.get("remote_cleaned"):continue
                for folder in ("in","out"):
                    listing=subprocess.run([a.rclone,"lsf",root+"/"+folder,"--files-only"],check=True,capture_output=True,text=True).stdout.splitlines()
                    if jid+".zip" in listing:rclone(a.rclone,"deletefile",root+"/"+folder+"/"+jid+".zip")
                save(f,{**marker,"remote_cleaned":True})
                if a.cleanup_local:
                    # Only generated transfer copies; originals and accepted numeric caches stay.
                    for folder in ("in","out"):
                        tmp=a.spool/folder/(jid+".zip")
                        if tmp.is_file():tmp.unlink()
        if a.pilot and (a.spool/"reports"/"pilot.json").exists():break
        pending=[p for p in (a.spool/"in").glob("*.zip") if not (a.spool/"accepted"/(p.stem+".json")).exists()]
        if not pending:stage(a.spool,a.exp,a.root,limit=a.limit,pilot=a.pilot)
        pending=[p for p in (a.spool/"in").glob("*.zip") if not (a.spool/"accepted"/(p.stem+".json")).exists()]
        if not pending:break
        for p in pending:rclone(a.rclone,"copyto",p,root+"/in/"+p.name)
        time.sleep(20)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp",type=P.Path,default=LAB/"experiments-20261226")
    p.add_argument("--root",type=P.Path,default=P.Path(r"F:\AIManiaMapper4k\sample beatmaps"))
    p.add_argument("--spool",type=P.Path,default=HERE/"spool")
    sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("status");sub.add_parser("bundle"); sub.add_parser("collect")
    q=sub.add_parser("stage");q.add_argument("--pilot",action="store_true");q.add_argument("--limit",type=int,default=8)
    q=sub.add_parser("approve-pilot");q.add_argument("--runtime-id",required=True)
    q=sub.add_parser("relay");q.add_argument("--remote",required=True);q.add_argument("--rclone",default="rclone");q.add_argument("--pilot",action="store_true");q.add_argument("--limit",type=int,default=8);q.add_argument("--minutes",type=int,default=180);q.add_argument("--allow-upload",action="store_true");q.add_argument("--cleanup-remote",action="store_true");q.add_argument("--cleanup-local",action="store_true")
    a=p.parse_args()
    if a.action=="status":
        _,rows,ph,done,_=read_context(a.exp); cloud=list((a.spool/"cloud-cache").glob("*.json")); print("audio",len(rows),"physical",len(ph),"local_stems",len(done),"cloud_stems",len(cloud))
    elif a.action=="bundle":spool_dirs(a.spool);print("source bundle SHA256",source_bundle(a.spool,a.exp,LAB))
    elif a.action=="stage":stage(a.spool,a.exp,a.root,limit=a.limit,pilot=a.pilot)
    elif a.action=="collect":collect(a.spool,a.exp)
    elif a.action=="approve-pilot":
        report=load(a.spool/"reports"/"pilot.json")
        if checked_hash(a.runtime_id)!=report["runtime_id"]: raise ValueError("reviewed runtime ID mismatch")
        if any(v["mask_and_coverage_max_abs"]>1e-6 for v in report["comparison"].values()): raise ValueError("pilot masks/coverage mismatch")
        save(a.spool/"reports"/"approved-runtime.json",{"runtime_id":a.runtime_id,"pilot_sha256":digest(report),"explicit_review":True})
    elif a.action=="relay":relay(a)
if __name__=="__main__":main()

