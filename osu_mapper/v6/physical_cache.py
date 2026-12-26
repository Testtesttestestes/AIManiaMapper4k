"""V6 G0 physical cache. Local authorized audio only, no downloading."""
from __future__ import annotations
import numpy as np
from scipy.fft import rfft, rfftfreq
from .artifacts import feature_schema_id, validate_feature_tensor
from .resampling import resample_aligned

RATE=24000
BANDS=(0,60,120,250,500,1000,2000,4000,8000,12001)
CONFIG={'rate':RATE,'fine_ms':1,'coarse_ms':10,'fft':[512,2048],'bands_hz':BANDS,'gain':'absolute_float_pcm','window':'centered_at_frame_midpoint','channel_policy':'mono_or_stereo_no_downmix','missing_stems':'masked','missing_mert':'masked'}

def schema(fields,ms):
    cols=[];start=0
    for name,width,units,mask in fields:
        role='feature' if mask else ('padding_mask' if name=='physical' else 'availability_mask')
        col={'name':name,'start':start,'width':width,'frame_ms':ms,'role':role,'dtype':'float32' if mask else 'bool','units':units}
        if mask:col.update(availability_mask=mask,padding_mask='physical')
        cols.append(col);start+=width
    return cols

FINE_SCHEMA=schema([('physical',1,'bool',None),('mix_known',1,'bool',None),('stereo_known',1,'bool',None),('delta_known',1,'bool',None),('stereo_delta_known',1,'bool',None),
 ('coverage',1,'fraction','mix_known'),('mid_rms',1,'pcm_rms','mix_known'),('mid_log_delta',1,'natural_log_ratio','delta_known'),
 ('lr_rms',2,'pcm_rms','stereo_known'),('lr_log_delta',2,'natural_log_ratio','stereo_delta_known')],1)
COARSE_SCHEMA=schema([('physical',1,'bool',None),('mix_known',1,'bool',None),('stereo_known',1,'bool',None),('flux_known',1,'bool',None),('stem_known',1,'bool',None),('mert_known',1,'bool',None),
 ('coverage',1,'fraction','mix_known'),('mid_rms',1,'pcm_rms','mix_known'),('lr_rms',2,'pcm_rms','stereo_known'),('side_rms',1,'pcm_rms','stereo_known'),
 ('mid_logband_short',9,'ln_pcm_power','mix_known'),('mid_logband_long',9,'ln_pcm_power','mix_known'),('mid_flux_short',9,'positive_ln_power_delta','flux_known'),
 ('lr_logband_short',18,'ln_pcm_power','stereo_known'),('side_logband_short',9,'ln_pcm_power','stereo_known'),
 ('short_window_support',1,'fraction','mix_known'),('long_window_support',1,'fraction','mix_known')],10)

def _ms_rms(wave,ns,step):
    n=(ns+step-1)//step
    buf=np.zeros((n*step,wave.shape[1]),np.float32);buf[:ns]=wave
    ct=np.minimum(step,ns-np.arange(n)*step)
    return np.sqrt(np.sum(buf.reshape(n,step,-1)**2,axis=1,dtype=np.float64)/ct[:,None]).astype(np.float32)

def _spectrum(wave,nframes,nfft):
    """Chunked centered windows; physical support separately recorded."""
    half=nfft//2; centers=np.arange(nframes)*240+120
    starts=centers-half
    coverage=np.maximum(0,np.minimum(starts+nfft,len(wave))-np.maximum(starts,0))/nfft
    padded=np.pad(wave,((half,half+240),(0,0)))
    win=np.hanning(nfft).astype(np.float32);norm=np.sum(win**2)*nfft
    freq=rfftfreq(nfft,1/RATE);indices=np.searchsorted(freq,BANDS)
    out=np.empty((nframes,9,wave.shape[1]),np.float32)
    for i in range(0,nframes,512):
        frames=padded[centers[i:i+512,None]+np.arange(nfft)[None,:]]
        power=np.abs(rfft(frames*win[None,:,None],axis=1))**2/norm
        for b,(lo,hi) in enumerate(zip(indices,indices[1:])):
            out[i:i+len(frames),b]=np.log(np.maximum(1e-12,power[:,lo:hi].sum(axis=1)))
    return out,coverage.astype(np.float32)

def physical_features(wave,sr):
    x=np.asarray(wave,dtype=np.float32)
    if x.ndim==1:x=x[:,None]
    if x.ndim!=2 or x.shape[1] not in (1,2) or not len(x) or not np.isfinite(x).all():
        raise ValueError('only finite native mono/stereo PCM is supported')
    aligned=resample_aligned(x,sr,RATE) if sr!=RATE else None
    y=(aligned.samples if aligned else x).astype(np.float32,copy=False)
    n=len(y);duration_ms=len(x)*1000/sr
    stereo=x.shape[1]==2
    mid=y.mean(axis=1,keepdims=True)
    specwave=np.concatenate([mid,y,(y[:,0:1]-y[:,1:2])*.5],axis=1) if stereo else mid
    f=_ms_rms(specwave,n,24);c=_ms_rms(specwave,n,240)
    fine=np.zeros((len(f),sum(a['width'] for a in FINE_SCHEMA)),np.float32)
    fine[:,0:2]=1;fine[:,2]=stereo;fine[1:,3]=1;fine[1:,4]=stereo
    fine[:,5]=np.clip(duration_ms-np.arange(len(f)),0,1)
    fine[:,6]=f[:,0];fine[1:,7]=np.diff(np.log(np.maximum(f[:,0],1e-12)))
    if stereo:
        fine[:,8:10]=f[:,1:3];fine[1:,10:12]=np.diff(np.log(np.maximum(f[:,1:3],1e-12)),axis=0)
    short,sc=_spectrum(specwave,len(c),512)
    long,lc=_spectrum(mid,len(c),2048)
    coarse=np.zeros((len(c),sum(a['width'] for a in COARSE_SCHEMA)),np.float32)
    coarse[:,0:2]=1;coarse[:,2]=stereo;coarse[1:,3]=1
    coarse[:,6]=np.clip((duration_ms-10*np.arange(len(c)))/10,0,1)
    coarse[:,7]=c[:,0]
    if stereo:coarse[:,8:10]=c[:,1:3];coarse[:,10]=c[:,3]
    coarse[:,11:20]=short[:,:,0];coarse[:,20:29]=long[:,:,0]
    coarse[1:,29:38]=np.maximum(0,np.diff(short[:,:,0],axis=0))
    if stereo:coarse[:,38:56]=short[:,:,1:3].reshape(-1,18);coarse[:,56:65]=short[:,:,3]
    coarse[:,65]=sc;coarse[:,66]=lc
    validate_feature_tensor(fine,FINE_SCHEMA,schema_id=feature_schema_id(FINE_SCHEMA))
    validate_feature_tensor(coarse,COARSE_SCHEMA,schema_id=feature_schema_id(COARSE_SCHEMA))
    return fine,coarse
