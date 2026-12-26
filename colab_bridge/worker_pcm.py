"""Colab notebook worker: bounded processing cell, no remote access or keep-alive."""
from __future__ import annotations
import argparse, importlib.metadata as md, json, os, pathlib as P, shutil, subprocess, sys, tempfile,time,zipfile
import numpy as np
import scipy, soundfile, torch, yaml
from bridge import read_job, validate_numeric, filehash, digest, load
from prepare_v6_stems import separate
from prepare_v6_physical import decode

def setup(weights,bagpath,device):
    from demucs.hf import load_safetensors_model
    from demucs.apply import BagOfModels
    if not torch.cuda.is_available() or device!="cuda":raise RuntimeError("select Colab GPU")
    bag=yaml.safe_load(bagpath.read_text())
    if bag["models"]!=["955717e8"]:raise ValueError("unexpected official model signature")
    model=BagOfModels([load_safetensors_model(str(weights))],bag.get("weights"),bag.get("segment")).eval()
    config={"model":"htdemucs","weights_sha256":filehash(weights),"bag_sha256":filehash(bagpath),"rate":model.samplerate,"sources":model.sources,
            "shifts":0,"segment_seconds":4.,"overlap":.25,"runner_sha256":filehash(P.Path(__file__).parent/"prepare_v6_stems.py"),
            "physical_producer_sha256":filehash(P.Path(__file__).parent/"osu_mapper/v6/physical_cache.py"),"stereo_input":True}
    # Actual numeric pipeline provenance, not a claim that Colab is bit-identical to Windows.
    import demucs,demucs.apply,demucs.hf
    runtime={"python":sys.version.split()[0],"torch":torch.__version__,"cuda":torch.version.cuda,"cudnn":torch.backends.cudnn.version(),
             "GPU":torch.cuda.get_device_name(0),"numpy":np.__version__,"scipy":scipy.__version__,"soundfile":soundfile.__version__,
             "libsndfile":soundfile.__libsndfile_version__,"demucs":md.version("demucs"),"safetensors":md.version("safetensors"),
             "tf32_matmul":torch.backends.cuda.matmul.allow_tf32,"tf32_cudnn":torch.backends.cudnn.allow_tf32,
             "demucs_sources":{n:filehash(P.Path(demucs.__file__).parent/n) for n in ("apply.py","hf.py","htdemucs.py","transformer.py")},
             "ffmpeg_sha256":filehash(P.Path(shutil.which("ffmpeg"))),"bundle_source_manifest":digest(load(P.Path(__file__).parent/"source-hashes.json"))}
    return model,config,runtime
def compute(path,out,model,config,runtime,ffmpeg,device,decoded=None,pcm_source=None):
    j,raw=read_job(path)
    if j["config"]!=config:raise ValueError("original model and producer identity mismatch")
    rid=digest(runtime)
    if j["mode"]=="production" and j["required_runtime"]!=rid:raise ValueError("runtime not approved by PC-side pilot")
    dest=out/(path.stem+".zip")
    if dest.exists():return False
    with tempfile.TemporaryDirectory() as d:
        d=P.Path(d)
        x,sr,decoder=decoded if decoded is not None else decode(raw,j["suffix"],ffmpeg,d)
        if (len(x),sr,x.shape[1])!=(j["native_samples"],j["sample_rate"],j["channels"]):raise ValueError("native decoder sample count/rate/channel mismatch")
        if j.get("pcm_sha256") and (digest(runtime)!=j["required_runtime"] or __import__("hashlib").sha256(np.ascontiguousarray(x,dtype="<f4").tobytes()).hexdigest()!=j["pcm_sha256"]):raise ValueError("PCM override mismatch")
        start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        f,c,res=separate(model,x,sr,device)
        features=d/"features.npz";np.savez(features,fine=f,coarse=c)
        validate_numeric(features,j)
        m={"job_id":path.stem,"audio_sha256":j["audio_sha256"],"config":config,"runtime":runtime,"runtime_id":rid,
           "native_samples":len(x),"sample_rate":sr,"channels":x.shape[1],"decoder":decoder,"cache_sha256":filehash(features),
           "pcm_source":pcm_source,"pcm_sha256":j.get("pcm_sha256"),"pcm_wrapper_sha256":filehash(P.Path(__file__)),"relative_mix_residual":res,"seconds":time.monotonic()-start,"peak_cuda_mib":torch.cuda.max_memory_allocated()/2**20}
        # Outer deflate shrinks numeric data; save each result immediately to mounted Drive.
        tmp=d/"result.zip"
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            z.writestr("result.json",json.dumps(m,allow_nan=False));z.write(features,"features.npz")
        partial=dest.with_suffix(".partial");shutil.copyfile(tmp,partial)
        if filehash(tmp)!=filehash(partial):raise ValueError("Drive write mismatch")
        os.replace(partial,dest)
    print("ready",path.stem[:12],"seconds",round(m["seconds"],2),"MiB",round(m["peak_cuda_mib"],1),flush=True)
    return True
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--drive",type=P.Path,required=True);p.add_argument("--weights",type=P.Path,required=True);p.add_argument("--bag",type=P.Path,required=True);p.add_argument("--minutes",type=int,default=180);p.add_argument("--idle-seconds",type=int,default=120);p.add_argument("--ffmpeg",default="ffmpeg")
    a=p.parse_args();inc=a.drive/"in";out=a.drive/"out";out.mkdir(parents=True,exist_ok=True)
    model,config,runtime=setup(a.weights,a.bag,"cuda")
    print("runtime ID",digest(runtime),runtime,flush=True)
    end=time.monotonic()+a.minutes*60;last=time.monotonic()
    while time.monotonic()<end:
        pending=[p for p in sorted(inc.glob("*.zip")) if not (out/(p.stem+".zip")).exists()]
        if not pending:
            if time.monotonic()-last>a.idle_seconds:break
            time.sleep(5);continue
        for path in pending:
            if time.monotonic()>=end:break
            compute(path,out,model,config,runtime,a.ffmpeg,"cuda");last=time.monotonic()
    print("session finished; processed output is on private Drive",flush=True)
if __name__=="__main__":main()

