"""Stereo source-aware numeric features from locally cached Demucs; no stem audio saved."""
import argparse, hashlib, json, os, pathlib, time, zipfile
os.environ['HF_HUB_OFFLINE']='1'
import numpy as np
import torch
from demucs.pretrained import get_model
from demucs.apply import apply_model
from osu_mapper.v6.resampling import resample_aligned
from osu_mapper.v6.physical_cache import physical_features, FINE_SCHEMA, COARSE_SCHEMA
from osu_mapper.v6.identity import digest
from prepare_v6_physical import decode, filehash, write_json

def separate(model,x,sr,device):
    if x.ndim==1:x=x[:,None]
    native_stereo=x.shape[1]==2
    if x.shape[1]==1:x=np.repeat(x,2,axis=1)
    if x.shape[1]!=2:raise ValueError('only mono/stereo supported')
    native_duration=len(x)*1000/sr
    fine_expected=(len(x)*1000+sr-1)//sr;coarse_expected=(len(x)*100+sr-1)//sr
    y=resample_aligned(x,sr,model.samplerate).samples.astype(np.float32,copy=False) if sr!=model.samplerate else x
    # Keep input on CPU: apply_model splits chunks and moves each to chosen device.
    mix=torch.from_numpy(np.ascontiguousarray(y.T))[None]
    with torch.inference_mode():
        stem=apply_model(model,mix,shifts=0,split=True,overlap=.25,segment=4.,device=torch.device(device),progress=False)[0].cpu().numpy()
    if stem.shape!=(len(model.sources),2,len(y)) or not np.isfinite(stem).all():raise ValueError('invalid separated source time grid')
    # Reconstruction residual is an alignment/sanity diagnostic, not source quality.
    total=stem.sum(0).T
    residual=float(np.sqrt(np.mean((total-y)**2,dtype=np.float64))/(np.sqrt(np.mean(y*y,dtype=np.float64))+1e-12))
    fine=[];coarse=[]
    for s in stem:
        f,c=physical_features(s.T,model.samplerate)
        f=f[:fine_expected];c=c[:coarse_expected]
        if len(f)!=fine_expected or len(c)!=coarse_expected:raise ValueError('stem feature duration mismatch')
        c[:,4]=1
        if not native_stereo:
            f[:,2]=0;f[:,4]=0;f[:,8:12]=0
            c[:,2]=0;c[:,8:11]=0;c[:,38:65]=0
        # Native source duration, not rounded resample clock.
        f[:,5]=np.clip(native_duration-np.arange(len(f)),0,1)
        c[:,6]=np.clip((native_duration-10*np.arange(len(c)))/10,0,1)
        fine.append(f);coarse.append(c)
    return np.stack(fine,axis=1),np.stack(coarse,axis=1),residual

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inventory',type=pathlib.Path,required=True)
    p.add_argument('--root',type=pathlib.Path,required=True)
    p.add_argument('--output',type=pathlib.Path,required=True)
    p.add_argument('--ffmpeg',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--probe-only',action='store_true')
    a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    # Pin locally cached official model files; fail closed if cache is missing.
    from huggingface_hub import hf_hub_download
    from demucs.hf import load_safetensors_model
    from demucs.apply import BagOfModels
    import yaml
    weight=pathlib.Path(hf_hub_download('adefossez/HTDemucs','955717e8.safetensors',local_files_only=True))
    bagpath=pathlib.Path(hf_hub_download('adefossez/HTDemucs','htdemucs.yaml',local_files_only=True))
    bag=yaml.safe_load(bagpath.read_text())
    if bag['models']!=['955717e8']:raise ValueError('unexpected model signature')
    model=BagOfModels([load_safetensors_model(str(weight))],bag.get('weights'),bag.get('segment')).eval()
    config={'model':'htdemucs','weights_sha256':filehash(weight),'bag_sha256':filehash(bagpath),'rate':model.samplerate,'sources':model.sources,'shifts':0,'segment_seconds':4.,'overlap':.25,'runner_sha256':filehash(__file__),'physical_producer_sha256':filehash(pathlib.Path(__file__).parent/'osu_mapper/v6/physical_cache.py'),'stereo_input':True}
    t=np.arange(44100*2,dtype=np.float32)/44100
    x=np.stack([.1*np.sin(440*2*np.pi*t),.1*np.sin(220*2*np.pi*t)],1)
    if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
    f,c,res=separate(model,x,44100,a.device)
    print('probe',f.shape,c.shape,res,'peak MiB',torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else None,flush=True)
    if a.probe_only:return
    inv=json.loads(a.inventory.read_text(encoding='utf8'));write_json(a.output/'schema.json',{'inventory_sha256':inv['inventory_sha256'],'config':config,'fine':FINE_SCHEMA,'coarse':COARSE_SCHEMA})
    identities={}
    for r in inv['records']:identities.setdefault(r['audio_sha256'],r)
    for i,(h,r) in enumerate(sorted(identities.items()),1):
        if a.limit and i>a.limit:break
        key=digest([h,config]);meta=a.output/(key+'.json');dest=a.output/(key+'.npz')
        if meta.exists() and dest.exists():continue
        row={'audio_sha256':h,'key':key}
        try:
            with zipfile.ZipFile(a.root/r['source']) as z:raw=z.read(r['audio'])
            if hashlib.sha256(raw).hexdigest()!=h:raise ValueError('source content changed')
            x,sr,decoder=decode(raw,pathlib.Path(r['audio']).suffix,a.ffmpeg,a.output)
            start=time.monotonic()
            if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
            fine,coarse,res=separate(model,x,sr,a.device)
            # Save numeric features only; no waveform or stems returned/persisted.
            tmp=dest.with_suffix('.tmp')
            with tmp.open('wb') as out:np.savez(out,fine=fine,coarse=coarse)
            with np.load(tmp,allow_pickle=False) as dat:
                if not np.array_equal(dat['fine'],fine) or not np.array_equal(dat['coarse'],coarse):raise ValueError('cache roundtrip')
            row.update(status='ready_stems',frames=len(coarse),fine_frames=len(fine),duration_ms=len(x)*1000/sr,native_stereo=x.shape[1]==2,seconds=time.monotonic()-start,relative_mix_residual=res,cache_sha256=filehash(tmp),peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else None)
            tmp.replace(dest)
        except (RuntimeError,ValueError,OSError) as exc:
            row.update(status='quarantine',error=str(exc))
            if a.device.startswith('cuda'):torch.cuda.empty_cache()
        write_json(meta,row)
        if i%10==0 or i==1:print(i,'/',len(identities),row['status'],row.get('seconds'),row.get('peak_cuda_mib'),row.get('error'),flush=True)
if __name__=='__main__':main()
