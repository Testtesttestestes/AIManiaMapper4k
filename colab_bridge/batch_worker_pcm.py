"""Colab-side one-batch runner, layered over the already-verified worker."""
from __future__ import annotations
import argparse, io, json, pathlib as P, shutil, tempfile, zipfile
import numpy as np
import bridge
from worker_pcm import setup, compute
from prepare_v6_physical import decode

def verify_manifest(directory, expected_sha):
    path=directory/"manifest.json"
    if bridge.filehash(path)!=bridge.checked_hash(expected_sha):raise ValueError("manifest hash mismatch")
    m=bridge.load(path)
    if m["version"]!=1 or m["manifest_id"]!=bridge.digest({k:v for k,v in m.items() if k!="manifest_id"}):raise ValueError("manifest identity")
    if not 1<=len(m["jobs"])<=8 or not 0<m["cap_bytes"]<=512*2**20 or m["reserve_bytes"]<1024*2**20:raise ValueError("batch limits")
    ids={bridge.checked_hash(e["job_id"]) for e in m["jobs"]}
    if len(ids)!=len(m["jobs"]):raise ValueError("duplicate job")
    if any(not isinstance(e["input_bytes"],int) or not isinstance(e["output_bound"],int) or min(e["input_bytes"],e["output_bound"])<=0 for e in m["jobs"]):raise ValueError("invalid byte bounds")
    if len({e["decoder"] for e in m["jobs"]})!=1:raise ValueError("mixed decoder batch")
    if sum(e["input_bytes"]+e["output_bound"] for e in m["jobs"])>m["cap_bytes"]:raise ValueError("batch cap")
    if {f.stem for f in (directory/"in").glob("*.zip")}!=ids:raise ValueError("input set mismatch")
    return m

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--batch",type=P.Path,required=True)
    a.add_argument("--manifest-sha",required=True)
    a.add_argument("--weights",type=P.Path,required=True)
    a.add_argument("--bag",type=P.Path,required=True)
    a.add_argument("--ffmpeg",default="ffmpeg")
    a.add_argument("--pcm-sidecar",type=P.Path)
    a.add_argument("--pcm-sha")
    v=a.parse_args();d=v.batch
    m=verify_manifest(d,v.manifest_sha)
    model,config,runtime=setup(v.weights,v.bag,"cuda")
    if bridge.digest(runtime)!=m["runtime_id"]:raise ValueError("runtime not approved by pilot")
    side=None; side_ids=set()
    if v.pcm_sidecar:
        if bridge.filehash(v.pcm_sidecar)!=bridge.checked_hash(v.pcm_sha):raise ValueError("sidecar hash")
        side=zipfile.ZipFile(v.pcm_sidecar)
        sd=json.loads(side.read("sidecar.json"));side_ids=set(sd["job_ids"])
        if sd["manifest_id"]!=m["manifest_id"] or not side_ids.issubset({e["job_id"] for e in m["jobs"]}) or set(side.namelist())!={x+".npy" for x in side_ids}|{"sidecar.json"}:raise ValueError("sidecar manifest")
    dest=d/"out";dest.mkdir(exist_ok=True)
    for e in m["jobs"]:
        jid=e["job_id"]; inp=d/"in"/(jid+".zip")
        if inp.stat().st_size!=e["input_bytes"] or bridge.filehash(inp)!=e["archive_sha256"]:raise ValueError("archive identity")
        j,b=bridge.read_job(inp)
        if j["version"]!=2 or j["mode"]!="production" or j["required_runtime"]!=m["runtime_id"] or j["config"]!=config or j["pcm_sha256"]!=e["pcm_sha256"] or j["decoder"]!=e["decoder"]:raise ValueError("job contract")
        if jid in side_ids:
            info=side.getinfo(jid+".npy")
            if info.file_size>j["native_samples"]*j["channels"]*4+65536:raise ValueError("sidecar uncompressed size")
            x=np.load(io.BytesIO(side.read(jid+".npy")),allow_pickle=False);sr=j["sample_rate"];decoder=j["decoder"]
            if x.dtype!=np.dtype("<f4") or x.ndim!=2 or not np.isfinite(x).all():raise ValueError("invalid PCM sidecar")
        else:
            with tempfile.TemporaryDirectory() as t:
                x,sr,decoder=decode(b,j["suffix"],v.ffmpeg,P.Path(t))
        pcm=bridge.sha(np.ascontiguousarray(x,dtype="<f4").tobytes())
        if (len(x),sr,x.shape[1],decoder,pcm)!=(j["native_samples"],j["sample_rate"],j["channels"],j["decoder"],j["pcm_sha256"]):raise ValueError("decoded PCM mismatch; no output written")
        del b
        out=dest/(jid+".zip")
        if not out.exists():
            if shutil.disk_usage(dest).free < m["reserve_bytes"]+e["output_bound"]:raise RuntimeError("Drive quota stop before inference")
            if shutil.disk_usage("/content").free < 2*e["output_bound"]+m["reserve_bytes"]:raise RuntimeError("runtime disk quota stop")
            compute(inp,dest,model,config,runtime,v.ffmpeg,"cuda",decoded=(x,sr,decoder),pcm_source="verified_local_sidecar" if jid in side_ids else "verified_cloud_decode")
        del x
        if out.stat().st_size>e["output_bound"]:raise ValueError("result exceeded bound; stop")
        with zipfile.ZipFile(out) as z:
            if set(z.namelist())!={"result.json","features.npz"} or z.testzip() is not None:raise ValueError("result archive")
            meta=json.loads(z.read("result.json")); data=z.read("features.npz")
            if meta["job_id"]!=jid or meta["audio_sha256"]!=j["audio_sha256"] or meta["config"]!=config or meta["runtime_id"]!=m["runtime_id"] or bridge.digest(meta["runtime"])!=meta["runtime_id"] or meta["decoder"]!=decoder or bridge.sha(data)!=meta["cache_sha256"]:raise ValueError("result mismatch")
            if (meta["native_samples"],meta["sample_rate"],meta["channels"])!=(j["native_samples"],j["sample_rate"],j["channels"]):raise ValueError("geometry")
            bridge.validate_numeric(io.BytesIO(data),j)
        receipt={"job_id":jid,"manifest_id":m["manifest_id"],"pcm_sha256":pcm,"decoder":decoder,
                 "result_sha256":bridge.filehash(out),"runtime_id":m["runtime_id"]}
        bridge.save(dest/(jid+".receipt.json"),receipt)
        print("VERIFIED",jid[:12],out.stat().st_size,flush=True)
    if side:side.close()
    print("BATCH_FINISHED",m["batch"],len(m["jobs"]),flush=True)
if __name__=="__main__":main()
