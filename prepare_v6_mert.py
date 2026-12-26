"""Offline MERT extraction on native convolution support; no remote downloads."""
import argparse, hashlib, json, os, pathlib, time, zipfile
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['USE_TF']='0'
import numpy as np
import torch
from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor
from safetensors.torch import load_file
from osu_mapper.v6.resampling import resample_aligned
from osu_mapper.v6.identity import digest
from prepare_v6_physical import decode, filehash, write_json

class Mert:
    def __init__(self,config_path,weights,device):
        self.dev=torch.device(device)
        cfg=AutoConfig.from_pretrained(str(config_path),trust_remote_code=True,local_files_only=True)
        self.model=AutoModel.from_config(cfg,trust_remote_code=True)
        missing,unexpected=self.model.load_state_dict(load_file(str(weights),device='cpu'),strict=False)
        if missing or unexpected:raise ValueError(f'weight key disagreement: missing={missing}, unexpected={unexpected}')
        self.model.eval().to(self.dev)
        self.proc=Wav2Vec2FeatureExtractor.from_pretrained(str(config_path),local_files_only=True)
        self.stride=1;self.rf=1
        for k,s in zip(cfg.conv_kernel,cfg.conv_stride):
            self.rf+=(k-1)*self.stride;self.stride*=s
        self.dim=cfg.hidden_size
        self.config={'native_rate':24000,'conv_stride':self.stride,'receptive_samples':self.rf,'layer_reduce':'mean_all_hidden_states_fp32','chunk_samples':240000,'overlap_samples':24000,'dtype':'float16','mono_input_only':True,'normalization':self.proc.do_normalize,'weights_sha256':filehash(weights),'runner_sha256':filehash(__file__),'config_hashes':{x.name:filehash(x) for x in config_path.iterdir() if x.suffix in ('.json','.py')},'torch':torch.__version__}
    def extract(self,x,sr):
        x=np.asarray(x,np.float32)
        if x.ndim==2:x=x.mean(axis=1)
        if sr!=24000:x=resample_aligned(x,sr,24000).samples.astype(np.float32,copy=False)
        n=len(x);step=self.config['chunk_samples'];ov=self.config['overlap_samples']
        starts=[];embs=[]
        for start in range(0,n,step):
            a=max(0,start-ov);b=min(n,start+step+ov)
            if b-a<self.rf:continue
            inp={k:v.to(self.dev) for k,v in self.proc(x[a:b],sampling_rate=24000,return_tensors='pt').items()}
            with torch.inference_mode():
                out=self.model(**inp,output_hidden_states=True)
                h=torch.stack(out.hidden_states).float().mean(0)[0].cpu().numpy()
            expected=1+(b-a-self.rf)//self.stride
            if len(h)!=expected:raise ValueError(f'expected {expected} convolution frames, got {len(h)}')
            ticks=a+np.arange(len(h),dtype=np.int64)*self.stride
            # Keep by exact start; the margin provides context, not fabricated observations.
            keep=(ticks>=start)&(ticks<min(start+step,n))&(ticks+self.rf<=n)
            starts.append(ticks[keep]);embs.append(h[keep])
        ts=np.concatenate(starts) if starts else np.empty(0,np.int64)
        h=np.concatenate(embs) if embs else np.empty((0,self.dim),np.float32)
        expect=np.arange(0,max(0,n-self.rf+1),self.stride,dtype=np.int64)
        if not np.array_equal(ts,expect) or not np.isfinite(h).all():raise ValueError('MERT native time coverage or finite check failed')
        half=h.astype(np.float16)
        if not np.isfinite(half).all():raise ValueError('embedding float16 overflow')
        err=float(np.max(np.abs(half.astype(np.float32)-h))) if h.size else 0
        return ts,half,err

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inventory',type=pathlib.Path,required=True)
    p.add_argument('--root',type=pathlib.Path,required=True)
    p.add_argument('--output',type=pathlib.Path,required=True)
    p.add_argument('--ffmpeg',required=True)
    p.add_argument('--model-config',type=pathlib.Path,required=True)
    p.add_argument('--weights',type=pathlib.Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    inv=json.loads(a.inventory.read_text(encoding='utf8')); model=Mert(a.model_config,a.weights,a.device)
    print('MERT loaded',model.config,flush=True)
    t=np.arange(24001,dtype=np.float32)/24000
    ticks,emb,err=model.extract(np.sin(440*2*np.pi*t),24000)
    print('synthetic native-clock probe',len(ticks),emb.shape,err,flush=True)
    identities={}
    for r in inv['records']:identities.setdefault(r['audio_sha256'],r)
    write_json(a.output/'schema.json',{'inventory_sha256':inv['inventory_sha256'],'config':model.config,'time':'start_sample+receptive_support; no extrapolation'})
    for i,(h,r) in enumerate(sorted(identities.items()),1):
        if a.limit and i>a.limit:break
        key=digest([h,model.config]);meta=a.output/(key+'.json');dest=a.output/(key+'.npz')
        if meta.exists() and dest.exists():continue
        row={'audio_sha256':h,'key':key}
        try:
            with zipfile.ZipFile(a.root/r['source']) as z:raw=z.read(r['audio'])
            if hashlib.sha256(raw).hexdigest()!=h:raise ValueError('source content changed')
            x,sr,decoder=decode(raw,pathlib.Path(r['audio']).suffix,a.ffmpeg,a.output)
            start=time.monotonic()
            if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
            ticks,emb,err=model.extract(x,sr)
            tmp=dest.with_suffix('.tmp')
            with tmp.open('wb') as f:np.savez(f,start_sample=ticks,embedding=emb)
            with np.load(tmp,allow_pickle=False) as dat:
                if not np.array_equal(dat['start_sample'],ticks) or not np.array_equal(dat['embedding'],emb):raise ValueError('cache roundtrip')
            row.update(status='ready_mert',frames=len(ticks),duration_ms=len(x)*1000/sr,seconds=time.monotonic()-start,max_fp16_abs_error=err,cache_sha256=filehash(tmp),peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else None)
            tmp.replace(dest)
        except (RuntimeError,ValueError,OSError) as exc:
            row.update(status='quarantine',error=str(exc))
            if a.device.startswith('cuda'):torch.cuda.empty_cache()
        write_json(meta,row)
        if i%10==0 or i==1:print(i,'/',len(identities),row['status'],row.get('seconds'),row.get('peak_cuda_mib'),row.get('error'),flush=True)
if __name__=='__main__':main()
