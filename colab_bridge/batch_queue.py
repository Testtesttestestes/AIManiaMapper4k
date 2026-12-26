"""Bounded, content-addressed V6 Colab queue; preparation never uploads or deletes."""
from __future__ import annotations
import argparse, io, json, pathlib as P, shutil, sys, tempfile, zipfile
import numpy as np
import bridge

MIB=2**20
CAP=512*MIB
RESERVE=1024*MIB
MAX_JOBS=8
HERE=P.Path(__file__).resolve().parent
LAB=HERE.parent
def output_bound(fine,coarse):
    # NPZ uncompressed size plus generous ZIP overhead including deflate expansion.
    return (16*(fine*12+coarse*67)*101+99)//100 + MIB
def pack(rows,cap=CAP,limit=MAX_JOBS):
    if not 0<cap<=CAP or not 1<=limit<=MAX_JOBS: raise ValueError("invalid batch limits")
    batches=[]
    for r in sorted(rows,key=lambda x:(x.get("pcm_bound",0)>0,x.get("decoder")!="libsndfile",x.get("decoder",""),x["duration_ms"],x["audio_sha256"])):
        n=r["input_bound"]+r["output_bound"]
        if n>cap: raise ValueError("individual job exceeds batch cap: "+r["audio_sha256"])
        if not batches or (batches[-1]["jobs"][0].get("decoder")!=r.get("decoder") or bool(batches[-1]["jobs"][0].get("pcm_bound"))!=bool(r.get("pcm_bound"))) or len(batches[-1]["jobs"])>=limit or batches[-1]["total_bound"]+n>cap:
            batches.append({"number":len(batches)+1,"jobs":[],"total_bound":0})
        batches[-1]["jobs"].append(r)
        batches[-1]["total_bound"]+=n
    return batches
def plan(exp,root,spool,cap,limit):
    inv,rows,ph,done,schema=bridge.read_context(exp)
    pilot=bridge.load(spool/"reports/pilot.json")
    if any(v["mask_and_coverage_max_abs"]>1e-6 for v in pilot["comparison"].values()):
        raise ValueError("pilot mask/coverage mismatch")
    accepted={x["audio_sha256"] for f in (spool/"accepted").glob("*.json")
              for x in [bridge.load(f)] if x["mode"]=="production"}
    pending=[]
    for h in sorted(set(rows)-set(done)-accepted):
        r=rows[h]; a=ph[h]
        with zipfile.ZipFile(bridge.safe_source(root,r["source"])) as z:
            size=z.getinfo(r["audio"]).file_size
        suffix=P.Path(r["audio"]).suffix.lower()
        pcm_bound=(a["native_samples"]*a["channels"]*4*101+99)//100 + MIB if suffix==".ogg" or a["decoder"]=="ffmpeg_native_pcm" else 0
        pending.append({"audio_sha256":h,"duration_ms":a["duration_ms"],"suffix":P.Path(r["audio"]).suffix.lower(),
            "decoder":a["decoder"],"encoded_bytes":size,"pcm_bound":pcm_bound,"input_bound":size+MIB+pcm_bound,
            "output_bound":output_bound(a["fine_frames"],a["coarse_frames"]),
            "fine_frames":a["fine_frames"],"coarse_frames":a["coarse_frames"]})
    oversize=[r for r in pending if r["input_bound"]+r["output_bound"]>cap]
    batches=pack([r for r in pending if r not in oversize],cap,limit)
    obj={"version":3,"inventory_sha256":inv,"runtime_id":pilot["runtime_id"],"pilot_sha256":bridge.digest(pilot),
         "config":schema["config"],"cap_bytes":cap,"reserve_bytes":RESERVE,"max_jobs":limit,
         "batches":batches,"pending_count":len(pending),"deferred_oversize":oversize}
    obj["plan_id"]=bridge.digest(obj)
    target=spool/"queues"/obj["plan_id"]/"plan.json"
    if target.exists():
        if bridge.load(target)!=obj:raise ValueError("existing plan mismatch")
    else:bridge.save(target,obj)
    print(json.dumps({"plan":str(target),"id":obj["plan_id"],"jobs":len(pending),"batches":len(batches),"deferred":len(oversize),"deferred_bounds":[r["input_bound"]+r["output_bound"] for r in oversize],
          "max_batch_bytes":max((b["total_bound"] for b in batches),default=0),
          "total_bound":sum(b["total_bound"] for b in batches),"first_counts":[len(b["jobs"]) for b in batches[:5]]}))
    return target
def load_plan(path):
    p=bridge.load(path); k=p.pop("plan_id")
    if bridge.digest(p)!=k:raise ValueError("plan digest mismatch")
    p["plan_id"]=k
    return p
def stage(path,n,exp,root,ffmpeg):
    p=load_plan(path); inv,rows,ph,done,schema=bridge.read_context(exp)
    if inv!=p["inventory_sha256"] or schema["config"]!=p["config"]:raise ValueError("inventory/config changed")
    if not 1<=n<=len(p["batches"]):raise ValueError("invalid batch")
    batch=p["batches"][n-1]
    if batch["number"]!=n:raise ValueError("invalid batch")
    directory=path.parent/f"batch-{n:03d}"; manifest_path=directory/"manifest.json"
    if manifest_path.exists():
        m=bridge.load(manifest_path)
        if m["plan_id"]!=p["plan_id"] or m["batch"]!=n:raise ValueError("manifest mismatch")
        if m["manifest_id"]!=bridge.digest({k:v for k,v in m.items() if k!="manifest_id"}):raise ValueError("manifest digest mismatch")
        for e in m["jobs"]:
            if bridge.filehash(directory/"in"/(e["job_id"]+".zip"))!=e["archive_sha256"]:raise ValueError("staged input corrupt")
        print("ALREADY_STAGED",manifest_path);return manifest_path
    # Extract the exact verified original bundle, including transitive dependencies.
    bundle=path.parent.parent.parent/"source-bundle.zip"
    if bridge.filehash(bundle)!="7d64401d33b43d12b5595af3ce0c059ceb94fcc56607dd5866f57ff1314565f3":raise ValueError("source bundle changed")
    code=path.parent/"verified-source"
    with zipfile.ZipFile(bundle) as z:
        hashes=json.loads(z.read("source-hashes.json"))
        if set(z.namelist())!=set(hashes)|{"source-hashes.json"}:raise ValueError("bundle members")
        for name,h in hashes.items():
            target=(code/name).resolve()
            if not target.is_relative_to(code.resolve()):raise ValueError("bundle path")
            data=z.read(name)
            if bridge.sha(data)!=h:raise ValueError("bundle hash")
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and bridge.filehash(target)!=h:raise ValueError("existing source conflict")
            if not target.exists():target.write_bytes(data)
    sys.path.insert(0,str(code))
    from prepare_v6_physical import decode
    (directory/"in").mkdir(parents=True,exist_ok=True)
    jobs=[]
    for r in batch["jobs"]:
        h=r["audio_sha256"]; a=ph[h]; row=rows[h]
        if h in done:raise ValueError("source now locally complete; regenerate queue")
        suffix=r["suffix"]
        if suffix not in (".mp3",".ogg",".wav",".flac",".m4a",".aac",".opus",".wma"):raise ValueError("unsupported codec")
        with zipfile.ZipFile(bridge.safe_source(root,row["source"])) as z: raw=z.read(row["audio"])
        if len(raw)!=r["encoded_bytes"] or bridge.sha(raw)!=h:raise ValueError("source archive changed")
        with tempfile.TemporaryDirectory() as d:
            x,sr,decoder=decode(raw,suffix,str(ffmpeg),P.Path(d))
        if (len(x),sr,x.shape[1],decoder)!=(a["native_samples"],a["sample_rate"],a["channels"],a["decoder"]):
            raise ValueError("local decoded identity changed")
        pcm=bridge.sha(np.ascontiguousarray(x,dtype="<f4").tobytes()); del x
        j={"version":2,"mode":"production","audio_sha256":h,"suffix":suffix,
           "inventory_sha256":inv,"native_samples":a["native_samples"],"sample_rate":sr,"channels":a["channels"],
           "fine_frames":a["fine_frames"],"coarse_frames":a["coarse_frames"],"config":schema["config"],
           "required_runtime":p["runtime_id"],"pcm_sha256":pcm,"decoder":decoder}
        jid=bridge.digest(j); dst=directory/"in"/(jid+".zip")
        if dst.exists():
            old,oldraw=bridge.read_job(dst)
            if old!=j or bridge.sha(oldraw)!=h:raise ValueError("staged job conflict")
        else:
            tmp=dst.with_suffix(".partial")
            with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_STORED) as z:
                z.writestr("job.json",json.dumps(j,sort_keys=True));z.writestr("audio"+suffix,raw)
            tmp.replace(dst)
        if dst.stat().st_size>r["input_bound"]:raise ValueError("input upper bound exceeded")
        jobs.append({"job_id":jid,"archive_sha256":bridge.filehash(dst),"input_bytes":dst.stat().st_size,"output_bound":r["output_bound"],"pcm_sha256":pcm,"decoder":decoder})
    m={"version":1,"plan_id":p["plan_id"],"batch":n,"runtime_id":p["runtime_id"],"cap_bytes":p["cap_bytes"],
       "reserve_bytes":p["reserve_bytes"],"jobs":jobs}
    if sum(e["input_bytes"]+e["output_bound"] for e in jobs)>p["cap_bytes"]:raise ValueError("staged batch too large")
    m["manifest_id"]=bridge.digest(m);bridge.save(manifest_path,m)
    print("STAGED",len(jobs),manifest_path,"manifest_sha256",bridge.filehash(manifest_path))
    return manifest_path

def accept(directory,spool,exp):
    m=bridge.load(directory/"manifest.json")
    if bridge.digest({k:v for k,v in m.items() if k!="manifest_id"})!=m["manifest_id"]:raise ValueError("manifest digest")
    approved=bridge.load(spool/"reports/approved-runtime.json")
    if approved["runtime_id"]!=m["runtime_id"] or not approved["explicit_review"]:raise ValueError("runtime not explicitly approved")
    ids={e["job_id"] for e in m["jobs"]}
    if len(ids)!=len(m["jobs"]):raise ValueError("duplicate job")
    # Prohibit accidental collection of unrelated, unaccepted result archives.
    if any(f.stem not in ids and not (spool/"accepted"/(f.stem+".json")).exists() for f in (spool/"out").glob("*.zip")):
        raise ValueError("unrelated unaccepted spool output")
    verified=[]
    for e in m["jobs"]:
        jid=bridge.checked_hash(e["job_id"]); inp=directory/"in"/(jid+".zip"); out=directory/"out"/(jid+".zip")
        receipt=bridge.load(directory/"out"/(jid+".receipt.json"))
        j,_=bridge.read_job(inp)
        if bridge.filehash(inp)!=e["archive_sha256"] or j["pcm_sha256"]!=e["pcm_sha256"] or j["decoder"]!=e["decoder"]:raise ValueError("input identity")
        expected={"job_id":jid,"manifest_id":m["manifest_id"],"pcm_sha256":e["pcm_sha256"],"decoder":e["decoder"],
                  "result_sha256":bridge.filehash(out),"runtime_id":m["runtime_id"]}
        if receipt!=expected:raise ValueError("receipt mismatch")
        with zipfile.ZipFile(out) as z:
            if set(z.namelist())!={"result.json","features.npz"} or z.testzip() is not None:raise ValueError("result archive invalid")
            meta=json.loads(z.read("result.json")); data=z.read("features.npz")
            if meta["job_id"]!=jid or meta["audio_sha256"]!=j["audio_sha256"] or meta["config"]!=j["config"] or meta["runtime_id"]!=m["runtime_id"] or bridge.digest(meta["runtime"])!=meta["runtime_id"] or meta["decoder"]!=j["decoder"] or bridge.sha(data)!=meta["cache_sha256"]:raise ValueError("result identity")
            bridge.validate_numeric(io.BytesIO(data),j)
        verified.append((inp,out))
    for inp,out in verified:
        for src,target in ((inp,spool/"in"/inp.name),(out,spool/"out"/out.name)):
            if target.exists():
                if bridge.filehash(src)!=bridge.filehash(target):raise ValueError("central spool conflict")
            else:bridge.atomic_copy(src,target)
    bridge.collect(spool,exp)
    for e in m["jobs"]:
        mark=bridge.load(spool/"accepted"/(e["job_id"]+".json"))
        if mark["result_sha256"]!=bridge.filehash(directory/"out"/(e["job_id"]+".zip")):raise ValueError("accepted marker mismatch")
    bridge.save(directory/"accepted.json",{"manifest_id":m["manifest_id"],"jobs":sorted(ids)})
    print("BATCH_ACCEPTED",m["batch"],len(ids),"no automatic deletion")
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--exp",type=P.Path,default=LAB/"experiments-20261226")
    a.add_argument("--root",type=P.Path,default=P.Path(r"F:\AIManiaMapper4k\sample beatmaps"))
    a.add_argument("--spool",type=P.Path,default=HERE/"spool")
    s=a.add_subparsers(dest="action",required=True)
    q=s.add_parser("plan");q.add_argument("--cap-mib",type=int,default=512);q.add_argument("--max-jobs",type=int,default=8)
    q=s.add_parser("stage");q.add_argument("plan",type=P.Path);q.add_argument("batch",type=int);q.add_argument("--ffmpeg",type=P.Path,default=P.Path(r"F:\AIManiaMapper4k\ffmpeg\ffmpeg.exe"))
    q=s.add_parser("accept");q.add_argument("directory",type=P.Path)
    v=a.parse_args()
    if v.action=="plan":plan(v.exp,v.root,v.spool,v.cap_mib*MIB,v.max_jobs)
    elif v.action=="stage":stage(v.plan,v.batch,v.exp,v.root,v.ffmpeg)
    else:accept(v.directory,v.spool,v.exp)
if __name__=="__main__":main()
