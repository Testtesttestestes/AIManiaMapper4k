"""Lossless sidecar for encoded sources whose cross-platform decoder differs."""
from __future__ import annotations
import argparse,io,json,pathlib as P,sys,tempfile,zipfile
import numpy as np
import bridge
def pack(directory,ffmpeg):
    m=bridge.load(directory/"manifest.json")
    if m["manifest_id"]!=bridge.digest({k:v for k,v in m.items() if k!="manifest_id"}):raise ValueError("manifest hash")
    code=directory.parent/"verified-source";sys.path.insert(0,str(code))
    from prepare_v6_physical import decode
    dest=directory/"pcm-sidecar.zip"
    ids=[];t=dest.with_suffix(".partial")
    if dest.exists():
        print("SIDECAR_EXISTS",dest.stat().st_size,bridge.filehash(dest));return
    with zipfile.ZipFile(t,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for e in m["jobs"]:
            jid=e["job_id"]; inp=directory/"in"/(jid+".zip")
            if bridge.filehash(inp)!=e["archive_sha256"]:raise ValueError("input changed")
            j,b=bridge.read_job(inp)
            if j["suffix"]!=".ogg" and j["decoder"]!="ffmpeg_native_pcm":continue
            with tempfile.TemporaryDirectory() as d:x,sr,decoder=decode(b,j["suffix"],str(ffmpeg),P.Path(d))
            x=np.ascontiguousarray(x,dtype="<f4")
            if (len(x),sr,x.shape[1],decoder,bridge.sha(x.tobytes()))!=(j["native_samples"],j["sample_rate"],j["channels"],j["decoder"],j["pcm_sha256"]):raise ValueError("PCM changed")
            f=io.BytesIO();np.save(f,x,allow_pickle=False)
            z.writestr(jid+".npy",f.getvalue());ids.append(jid)
        z.writestr("sidecar.json",json.dumps({"manifest_id":m["manifest_id"],"job_ids":ids},sort_keys=True))
    t.replace(dest);print("SIDECAR",len(ids),dest.stat().st_size,bridge.filehash(dest))
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("directory",type=P.Path);a.add_argument("--ffmpeg",type=P.Path,default=P.Path(r"F:\AIManiaMapper4k\ffmpeg\ffmpeg.exe"));v=a.parse_args();pack(v.directory,v.ffmpeg)
if __name__=="__main__":main()
