"""Local chart hashes vs public official beatmapset metadata; no downloads."""
import argparse, collections, hashlib, json, pathlib, re, time, zipfile, html
import requests
from datetime import datetime, timezone

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inventory',type=pathlib.Path,required=True)
    p.add_argument('--root',type=pathlib.Path,required=True)
    p.add_argument('--output',type=pathlib.Path,required=True)
    p.add_argument('--interval',type=float,default=1.2)
    a=p.parse_args()
    inv=json.loads(a.inventory.read_text(encoding='utf8'))
    a.output.mkdir(parents=True,exist_ok=True)
    groups=collections.defaultdict(list)
    for r in inv['records']:groups[int(r['set_id'])].append(r)
    sess=requests.Session()
    sess.headers['User-Agent']='local dataset provenance audit (metadata only)'
    for num,(sid,rows) in enumerate(sorted(groups.items()),1):
        dest=a.output/f'{sid}.json'
        if dest.exists():
            old=json.loads(dest.read_text(encoding='utf8'))
            if not old.get('error') and all(x.get('published_match') or 'last_updated' in x for x in old['records']):continue
        result={'set_id':sid,'url':f'https://osu.ppy.sh/beatmapsets/{sid}','inventory_sha256':inv['inventory_sha256'],'checked_at':datetime.now(timezone.utc).isoformat(),'records':[]}
        try:
            resp=sess.get(result['url'],timeout=20)
            result['http_status']=resp.status_code
            if resp.status_code==429:
                print('Rate limited; stopping without repeated requests',flush=True);break
            resp.raise_for_status()
            match=re.search(r'<script[^>]*id="json-beatmapset"[^>]*>(.*?)</script>',resp.text,re.S)
            if not match:raise ValueError('official metadata not present')
            try:remote=json.loads(match[1])
            except json.JSONDecodeError:remote=json.loads(html.unescape(match[1]))
            if remote['id']!=sid:raise ValueError('set identity mismatch')
            maps={int(b['id']):b for b in remote['beatmaps']}
            result['set_status']=remote.get('status')
            result['set_last_updated']=remote.get('last_updated')
            result['ranked_date']=remote.get('ranked_date')
            for r in rows:
                loc=a.root/r['source']
                with zipfile.ZipFile(loc) as z: raw=z.read(r['chart'])
                if hashlib.sha256(raw).hexdigest()!=r['chart_sha256']:raise ValueError('local chart changed since inventory')
                md5=hashlib.md5(raw).hexdigest()
                b=maps.get(int(r['beatmap_id']))
                lf=raw.replace(b'\r\n',b'\n')
                variants={'lf':lf,'crlf':lf.replace(b'\n',b'\r\n'),'lf_no_bom':lf.removeprefix(b'\xef\xbb\xbf'),'crlf_no_bom':lf.removeprefix(b'\xef\xbb\xbf').replace(b'\n',b'\r\n')}
                local_taps=sum(not n[3] for n in r['notes']);local_ln=sum(n[3] for n in r['notes'])
                check={'local_taps':local_taps,'local_ln':local_ln,'official_circles':b.get('count_circles') if b else None,'official_sliders':b.get('count_sliders') if b else None,'official_spinners':b.get('count_spinners') if b else None,'last_updated':b.get('last_updated') if b else None,'official_cs':b.get('cs') if b else None,'object_count_match':bool(b and b.get('count_circles')==local_taps and b.get('count_sliders')==local_ln and b.get('count_spinners')==0),'serialization_match':[k for k,v in variants.items() if b and hashlib.md5(v).hexdigest()==b.get('checksum')],'record_id':r['record_id'],'local_md5':md5,'beatmap_id':r['beatmap_id'],'source_md5':b.get('checksum') if b else None,'status':b.get('status') if b else None,'mode':b.get('mode') if b else None,'version':b.get('version') if b else None,'user_id':b.get('user_id') if b else None,'published_match':bool(b and b.get('checksum')==md5 and b.get('mode')=='mania' and b.get('beatmapset_id')==sid),'ranked_match':bool(b and b.get('checksum')==md5 and b.get('mode')=='mania' and b.get('beatmapset_id')==sid and b.get('status')=='ranked')}
                result['records'].append(check)
        except (requests.RequestException,ValueError,KeyError,OSError) as exc:result['error']=str(exc)
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False),encoding='utf8');tmp.replace(dest)
        if num%10==0 or num==1: print(num,'/',len(groups),'set metadata processed',flush=True)
        time.sleep(max(1,a.interval))
if __name__=='__main__':main()
