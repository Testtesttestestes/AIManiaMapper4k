"""One input archive, one output archive per V6 batch. No automatic deletion."""
from __future__ import annotations
import argparse, io, json, pathlib as P, shutil, subprocess, sys, tempfile, zipfile
import bridge
MIB=2**20
def manifest(path):
    m=bridge.load(path)
    if m["manifest_id"]!=bridge.digest({k:v for k,v in m.items() if k!="manifest_id"}):raise ValueError("manifest digest")
    if not 1<=len(m["jobs"])<=8 or not 0<m["cap_bytes"]<=512*MIB or m["reserve_bytes"]<1024*MIB:raise ValueError("manifest limits")
    ids={bridge.checked_hash(e["job_id"]) for e in m["jobs"]}
    if len(ids)!=len(m["jobs"]):raise ValueError("duplicate ID")
    if any(not isinstance(e["input_bytes"],int) or not isinstance(e["output_bound"],int) or min(e["input_bytes"],e["output_bound"])<=0 for e in m["jobs"]):raise ValueError("invalid bounds")
    if sum(e["input_bytes"]+e["output_bound"] for e in m["jobs"])>m["cap_bytes"]:raise ValueError("batch cap")
    return m
def make_zip(path,files):
    if path.exists():raise FileExistsError(path)
    tmp=path.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_STORED) as z:
        for name,f in files:z.write(f,name)
    tmp.replace(path)
    return bridge.filehash(path)
def pack(directory):
    m=manifest(directory/"manifest.json"); files=[("manifest.json",directory/"manifest.json")]
    for e in m["jobs"]:
        f=directory/"in"/(e["job_id"]+".zip")
        if f.stat().st_size!=e["input_bytes"] or bridge.filehash(f)!=e["archive_sha256"]:raise ValueError("staged input changed")
        files.append(("in/"+f.name,f))
    dest=directory/"batch-input.zip"
    if dest.exists():
        with zipfile.ZipFile(dest) as z:
            if z.namelist()!=[n for n,_ in files] or any(bridge.sha(z.read(n))!=bridge.filehash(f) for n,f in files):raise ValueError("existing input archive changed")
        h=bridge.filehash(dest)
    else:h=make_zip(dest,files)
    print("BATCH_INPUT",dest.stat().st_size,h,dest)
def extract_exact(z, dest, files):
    if len(z.namelist())!=len(files) or set(z.namelist())!=set(files):raise ValueError("unexpected archive members")
    for name,bound in files.items():
        info=z.getinfo(name)
        if info.file_size>bound:raise ValueError("archive member exceeds bound")
        target=(dest/name).resolve()
        if not target.is_relative_to(dest.resolve()):raise ValueError("path escape")
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if bridge.sha(z.read(name))!=bridge.filehash(target):raise ValueError("existing extracted file conflict")
            continue
        tmp=target.with_suffix(target.suffix+".partial")
        with z.open(name) as x,tmp.open("wb") as y:shutil.copyfileobj(x,y)
        tmp.replace(target)
def run(inp,expected,out,weights,bag,sidecar=None,side_sha=None):
    if bridge.filehash(inp)!=bridge.checked_hash(expected):raise ValueError("input archive hash")
    if out.exists():raise FileExistsError("output exists; download and verify instead of overwriting")
    with zipfile.ZipFile(inp) as z:
        if z.getinfo("manifest.json").file_size>65536:raise ValueError("manifest too large")
        m=json.loads(z.read("manifest.json"))
        # Deterministic isolated directory keeps finished jobs on a still-live runtime.
        work=P.Path("/content/v6-batches")/bridge.checked_hash(m["manifest_id"])
        work.mkdir(parents=True,exist_ok=True)
        mf=work/"manifest.json"
        if mf.exists() and mf.read_bytes()!=z.read("manifest.json"):raise ValueError("manifest conflict")
        if not mf.exists():mf.write_bytes(z.read("manifest.json"))
        m=manifest(mf)
        if sidecar:
            if bridge.filehash(sidecar)!=bridge.checked_hash(side_sha):raise ValueError("sidecar SHA mismatch")
            if inp.stat().st_size+sidecar.stat().st_size+sum(e["output_bound"] for e in m["jobs"])>m["cap_bytes"]:raise RuntimeError("sidecar pushes batch beyond cap; re-plan smaller batch")
        if shutil.disk_usage(out.parent).free<m["reserve_bytes"]+sum(e["output_bound"] for e in m["jobs"])+MIB:raise RuntimeError("Drive quota stop before work")
        if shutil.disk_usage(work).free<2*m["cap_bytes"]+m["reserve_bytes"]:raise RuntimeError("runtime quota stop")
        files={"manifest.json":65536,**{"in/"+e["job_id"]+".zip":e["input_bytes"] for e in m["jobs"]}}
        extract_exact(z,work,files)
    args=[sys.executable,"-B",str(P.Path(__file__).with_name("batch_worker_pcm.py")),"--batch",str(work),"--manifest-sha",bridge.filehash(mf),"--weights",str(weights),"--bag",str(bag)]
    if sidecar:args+=["--pcm-sidecar",str(sidecar),"--pcm-sha",side_sha]
    subprocess.run(args,check=True)
    files=[("manifest.json",mf)]
    for e in m["jobs"]:
        jid=e["job_id"]
        files.extend((("out/"+jid+".zip",work/"out"/(jid+".zip")),("out/"+jid+".receipt.json",work/"out"/(jid+".receipt.json"))))
    if shutil.disk_usage(out.parent).free<m["reserve_bytes"]+sum(f.stat().st_size for _,f in files)+MIB:raise RuntimeError("Drive quota stop before bundle write")
    tempout=work/"batch-output.zip"
    if tempout.exists():
        with zipfile.ZipFile(tempout) as z:
            if z.namelist()!=[n for n,_ in files] or any(bridge.sha(z.read(n))!=bridge.filehash(f) for n,f in files):raise ValueError("existing output bundle conflict")
        h=bridge.filehash(tempout)
    else:h=make_zip(tempout,files)
    partial=out.with_suffix(".partial");shutil.copyfile(tempout,partial)
    if bridge.filehash(partial)!=h:raise ValueError("Drive write mismatch")
    partial.replace(out)
    print("BATCH_OUTPUT",out.stat().st_size,h,flush=True)
def receive(directory,archive,expected):
    if bridge.filehash(archive)!=bridge.checked_hash(expected):raise ValueError("result archive checksum")
    mf=directory/"manifest.json";m=manifest(mf)
    files={"manifest.json":65536}
    for e in m["jobs"]:
        jid=e["job_id"];files["out/"+jid+".zip"]=e["output_bound"];files["out/"+jid+".receipt.json"]=65536
    with zipfile.ZipFile(archive) as z:
        if z.getinfo("manifest.json").file_size>65536 or z.read("manifest.json")!=mf.read_bytes():raise ValueError("result manifest mismatch")
        extract_exact(z,directory,files)
    print("RECEIVED",m["batch"],"run batch_queue accept to validate and import")
def main():
    a=argparse.ArgumentParser(description=__doc__);s=a.add_subparsers(dest="action",required=True)
    q=s.add_parser("pack");q.add_argument("directory",type=P.Path)
    q=s.add_parser("run");q.add_argument("input",type=P.Path);q.add_argument("input_sha");q.add_argument("output",type=P.Path);q.add_argument("--weights",type=P.Path,required=True);q.add_argument("--bag",type=P.Path,required=True);q.add_argument("--pcm-sidecar",type=P.Path);q.add_argument("--pcm-sha")
    q=s.add_parser("receive");q.add_argument("directory",type=P.Path);q.add_argument("archive",type=P.Path);q.add_argument("output_sha")
    v=a.parse_args()
    if v.action=="pack":pack(v.directory)
    elif v.action=="run":run(v.input,v.input_sha,v.output,v.weights,v.bag,v.pcm_sidecar,v.pcm_sha)
    else:receive(v.directory,v.archive,v.output_sha)
if __name__=="__main__":main()
