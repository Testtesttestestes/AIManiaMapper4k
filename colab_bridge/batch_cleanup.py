"""Delete only checksum-verified generated transport ZIP copies after batch acceptance."""
from __future__ import annotations
import argparse,pathlib as P,zipfile,json
import bridge
def cleanup(d,spool,input_sha,output_sha,apply,sidecar_sha=None):
    d=d.resolve();spool=spool.resolve()
    if not d.is_relative_to(spool/"queues"):raise ValueError("outside queue")
    m=bridge.load(d/"manifest.json"); accepted=bridge.load(d/"accepted.json")
    if m["manifest_id"]!=bridge.digest({k:v for k,v in m.items() if k!="manifest_id"}) or accepted["manifest_id"]!=m["manifest_id"]:raise ValueError("manifest/acceptance mismatch")
    ids={bridge.checked_hash(e["job_id"]) for e in m["jobs"]}
    if set(accepted["jobs"])!=ids:raise ValueError("partial acceptance")
    candidates=[(d/"batch-input.zip",bridge.checked_hash(input_sha)),(d/"batch-output.zip",bridge.checked_hash(output_sha))]
    if sidecar_sha: candidates.append((d/"pcm-sidecar.zip",bridge.checked_hash(sidecar_sha)))
    for e in m["jobs"]:
        jid=e["job_id"];mark=bridge.load(spool/"accepted"/(jid+".json"));receipt=bridge.load(d/"out"/(jid+".receipt.json"))
        if mark["mode"]!="production" or mark["runtime_id"]!=m["runtime_id"] or mark["result_sha256"]!=receipt["result_sha256"] or receipt["pcm_sha256"]!=e["pcm_sha256"] or receipt["manifest_id"]!=m["manifest_id"]:raise ValueError("receipt mismatch")
        h=bridge.checked_hash(mark["audio_sha256"])
        # Find accepted numeric cache via metadata; preserve it and verify actual bytes.
        matches=[]
        for f in (spool/"cloud-cache").glob("*.json"):
            meta=bridge.load(f)
            if meta["job_id"]==jid and meta["audio_sha256"]==h and meta["runtime_id"]==m["runtime_id"]: matches.append((f,meta))
        if len(matches)!=1:raise ValueError("accepted cache missing/ambiguous")
        mp,meta=matches[0]; npz=mp.with_suffix(".npz")
        if bridge.filehash(npz)!=meta["cache_sha256"]:raise ValueError("final numeric cache changed")
        if meta["key"]!=bridge.digest([h,meta["config"],m["runtime_id"],"colab-stems-v1"]):raise ValueError("final cache identity")
        for path,digest in ((d/"in"/(jid+".zip"),e["archive_sha256"]),(spool/"in"/(jid+".zip"),e["archive_sha256"]),(d/"out"/(jid+".zip"),mark["result_sha256"]),(spool/"out"/(jid+".zip"),mark["result_sha256"])):
            candidates.append((path,bridge.checked_hash(digest)))
    log=d/"cleanup.json"; expected={"manifest_id":m["manifest_id"],"candidates":[{"path":str(f),"sha256":h} for f,h in candidates]}
    prior=bridge.load(log) if log.exists() else None
    if prior and {k:prior[k] for k in expected}!=expected:raise ValueError("cleanup log mismatch")
    for f,h in candidates:
        if f.suffix!=".zip" or not f.resolve().is_relative_to(spool) or f.is_symlink():raise ValueError("unsafe path")
        if f.exists():
            if bridge.filehash(f)!=h:raise ValueError("zip changed: "+str(f))
        elif not prior:raise ValueError("first cleanup missing transport: "+str(f))
    print("CLEANUP_VERIFIED",len(candidates),"apply",apply)
    if apply:
        bridge.save(log,{**expected,"complete":False})
        for f,h in candidates:
            if f.exists():
                if bridge.filehash(f)!=h:raise ValueError("zip changed before deletion")
                f.unlink()
        bridge.save(log,{**expected,"complete":True})
        print("CLEANUP_COMPLETE")
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("directory",type=P.Path);a.add_argument("input_sha");a.add_argument("output_sha");a.add_argument("--apply",action="store_true");a.add_argument("--sidecar-sha");a.add_argument("--spool",type=P.Path,default=P.Path(__file__).resolve().parent/"spool")
    v=a.parse_args();cleanup(v.directory,v.spool,v.input_sha,v.output_sha,v.apply,v.sidecar_sha)
if __name__=="__main__":main()
