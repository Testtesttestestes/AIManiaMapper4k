// Codex/Dot Code Mode helper; not standalone Node.js. Configure private values at run time, never commit account/file IDs, paths, or tokens. See CHECKPOINT_2026-12-26.md.
async function pipeline(config,limit=6){
const B=config.base,PY=config.python,P=config.plan,ROOT=config.productionFolder,PROG=config.progressFile,MCP=config.mcpSession;
if(!B||!PY||!P||!ROOT||!PROG||!MCP)throw Error('Missing private runtime config');
let q=x=>"'"+x.replaceAll("'","''")+"'",sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function cmd(c,write=false,desc="Сохранить проверенный пакет"){let x=await tools.exec_command({cmd:c,yield_time_ms:1000,max_output_tokens:2000,...(write?{sandbox_permissions:"require_escalated",justification:desc}:{})});let out=x.output;while(x.session_id){x=await tools.write_stdin({session_id:x.session_id,chars:"",yield_time_ms:1000,max_output_tokens:2000});out+="\n"+x.output;}if(x.exit_code!==0)throw Error(out.slice(-2500));return out;}
async function py(s,desc){return cmd("$code=@'\n"+s+"\n'@\n& "+q(PY)+" -B -c $code",true,desc)}
async function state(){return JSON.parse((await cmd("Get-Content -Raw -LiteralPath "+q(B+"\\spool\\relay-state.json"))).trim())}
async function save(s){let d=dir(s.active_batch);await py(`import pathlib as P,sys,json\nb=P.Path(r'${B}');sys.path.insert(0,str(b));import bridge\nbridge.save(P.Path(r'${d}')/'relay.json',json.loads(${JSON.stringify(JSON.stringify(s))}))`,"Сохранить контрольную точку пакета")}
async function counts(){let t=await cmd("& "+q(PY)+" -B "+q(B+"\\bridge.py")+" status");let m=t.match(/local_stems (\d+) cloud_stems (\d+)/);if(!m)throw Error(t);return [Number(m[1]),Number(m[2])]}
async function progress(txt){let p=B+"\\spool\\PROGRESS.txt";await cmd("[IO.File]::WriteAllText("+q(p)+","+q("AIManiaMapper V6 Demucs\n"+txt+"\n")+",(New-Object System.Text.UTF8Encoding($false)))",true,"Обновить файл прогресса");let r=await tools.mcp__codex_apps__google_drive_update_file({fileId:PROG,file_uri:p,mime_type:"text/plain"});if(!r.structuredContent?.success)text("Progress-file update not confirmed")}
function clean(x){return x.replace(/\x08\r\n/g,"").replace(/\x1b\[[0-9;]*[A-Za-z]/g,"").replace(/\r/g,"")}
async function mcp(name,args){let j=JSON.stringify({name,arguments:args});if(j.length>=490)throw Error("MCP command too long");let r=await tools.write_stdin({session_id:MCP,chars:j+"\n",yield_time_ms:1000,max_output_tokens:6000});let o=r.output,limit=Date.now()+420000;while(!o.includes("READY")&&Date.now()<limit){r=await tools.write_stdin({session_id:MCP,chars:"",yield_time_ms:1000,max_output_tokens:6000});o+=r.output;}let t=clean(o),k=t.indexOf("RESULT "),end=t.lastIndexOf("READY");if(k<0||end<0)throw Error("MCP pending/failed: "+t.slice(-1200));let obj=JSON.parse(t.substring(k+7,end).trim());if(obj.isError)throw Error(JSON.stringify(obj).slice(0,1000));return obj.structuredContent}
async function waitCell(s){let deadline=Date.now()+600000;while(Date.now()<deadline){let idx=s.active_cell_index??34;let r=await mcp("get_cells",{cellIndexStart:idx,cellIndexEnd:idx,includeOutputs:true});let c=r.cells?.[0];if(c?.id!==s.active_cell)throw Error("Active cell identity mismatch");let textout=c.outputs?.flatMap(o=>o.text??[]).join("")??"";let count=(textout.match(/VERIFIED [0-9a-f]+/g)||[]).length,fin=textout.match(/BATCH_OUTPUT\s+(\d+)\s+([0-9a-f]{64})/);if(c.execution_count!=null){if(fin&&textout.includes("EXIT 0"))return {bytes:Number(fin[1]),sha256:fin[2]};throw Error("Actual cell finished without success: "+JSON.stringify(c.outputs).slice(-2000))}if(count!==s.current_verified){s.current_verified=count;await save(s)}await sleep(20000)}throw Error("Cell is still unconfirmed; preserve state, do not rerun")}
async function metadata(id,folder,v){let x=await tools.mcp__codex_apps__google_drive_get_file_metadata({fileId:id,fields:"id,name,size,sha256Checksum,shared,parents,mimeType"});let m=x.structuredContent;if(m.sha256_checksum!==v.sha256||m.size!==String(v.bytes)||m.parent_ids?.[0]!==folder||m.shared!==false)throw Error("Drive file identity mismatch");return {...v,id}}
async function findOutput(folder,v){for(let i=0;i<24;i++){let r=await tools.mcp__codex_apps__google_drive_list_folder({url:"https://drive.google.com/drive/folders/"+folder,top_k:20});let f=r.structuredContent?.files?.filter(x=>x.title==="batch-output.zip")??[];if(f.length===1)return metadata(f[0].id,folder,v);if(f.length>1)throw Error("duplicate output");await sleep(5000)}throw Error("Drive output not visible")}
function dir(n){return B+"\\spool\\queues\\"+P+"\\batch-"+String(n).padStart(3,"0")}
async function collect(s){let d=dir(s.active_batch);let r=await tools.mcp__codex_apps__google_drive_fetch({url:"https://drive.google.com/file/d/"+s.output.id+"/view",download_raw_file:true,include_base64:false});let u=r.structuredContent?.file_uri?.download_url;if(!u)throw Error("Download reference missing");const script=`import pathlib as P,sys,requests,hashlib\nb=P.Path(r'${B}');sys.path.insert(0,str(b));import bridge,batch_transport as t,batch_queue as q\nd=P.Path(r'${d}');f=d/'batch-output.zip';h='${s.output.sha256}'\nif not f.exists():\n temp=f.with_suffix('.partial');size=0;hs=hashlib.sha256()\n with requests.get(${JSON.stringify(u)},timeout=(20,240),stream=True) as r:\n  r.raise_for_status()\n  with temp.open('wb') as out:\n   for chunk in r.iter_content(2**20):\n    size+=len(chunk);assert size<=${s.output.bytes};hs.update(chunk);out.write(chunk)\n assert size==${s.output.bytes} and hs.hexdigest()==h\n temp.replace(f)\nassert bridge.filehash(f)==h\nt.receive(d,f,h);q.accept(d,b/'spool',b.parent/'experiments-20261226')`;text(await py(script,"Скачать и сохранить числовые признаки"));s.phase="accepted_cleanup_pending";await save(s);
let cc="& "+q(PY)+" -B "+q(B+"\\batch_cleanup.py")+" "+q(d)+" "+s.input.sha256+" "+s.output.sha256+(s.sidecar?" --sidecar-sha "+s.sidecar.sha256:"");text(await cmd(cc));for(const f of [s.input,s.sidecar,s.output].filter(Boolean)){
 const url="https://drive.google.com/drive/folders/"+s.batch_folder_id;
 let listing=await tools.mcp__codex_apps__google_drive_list_folder({url,top_k:20});
 if(!listing.structuredContent?.files)throw Error("Drive listing unavailable");
 if(!listing.structuredContent.files.some(x=>x.id===f.id))continue;
 await metadata(f.id,s.batch_folder_id,f);
 let r=await tools.mcp__codex_apps__google_drive_delete_file({url:"https://drive.google.com/file/d/"+f.id+"/view"});
 if(!r.structuredContent?.success){
  let check=await tools.mcp__codex_apps__google_drive_list_folder({url,top_k:20});
  if(!check.structuredContent?.files)throw Error("Uncertain deletion");
  if(check.structuredContent.files.some(x=>x.id===f.id)){
   await metadata(f.id,s.batch_folder_id,f);
   r=await tools.mcp__codex_apps__google_drive_delete_file({url:"https://drive.google.com/file/d/"+f.id+"/view"});
   if(!r.structuredContent?.success){let after=await tools.mcp__codex_apps__google_drive_list_folder({url,top_k:20});if(!after.structuredContent?.files||after.structuredContent.files.some(x=>x.id===f.id))throw Error("Drive delete retry not confirmed: "+JSON.stringify(r.content??r.structuredContent).slice(0,700));}
  }
 }
}
let rr=await tools.mcp__codex_apps__google_drive_list_folder({url:"https://drive.google.com/drive/folders/"+s.batch_folder_id,top_k:20});if(rr.structuredContent?.files?.length!==0)throw Error("Drive folder not empty");text(await cmd(cc+" --apply",true,"Удалить верифицированные временные ZIP"));s.phase="accepted_cleaned";await save(s);let [loc,cloud]=await counts();notify(`Verified ${loc+cloud}/733; batch ${s.active_batch} saved and cleaned.`);if(cloud%32===0)await tools.mcp__codex_apps__user_message_send_message({channel:"chatgpt",text:`Обработка продолжается: ${loc+cloud}/733 проверены и сохранены (${cloud} в Colab).`});return s}

let old=await state();
if(old.phase!=="accepted_cleaned")throw Error("Pipeline requires an accepted-cleaned boundary");
let start=old.active_batch+1;
let raw=await cmd("$p="+q(B+"\\spool\\queues\\"+P+"\\plan.json")+"; $j=Get-Content -Raw -LiteralPath $p | ConvertFrom-Json; @($j.batches | Where-Object { $_.number -ge "+start+" -and $_.number -lt "+(start+limit)+" } | ForEach-Object { @{number=$_.number;bound=$_.total_bound;inputBound=($_.jobs|Measure-Object -Property input_bound -Sum).Sum;outputBound=($_.jobs|Measure-Object -Property output_bound -Sum).Sum;pcm=(@($_.jobs|Where-Object {$_.pcm_bound -gt 0}).Count -gt 0)} }) | ConvertTo-Json -Compress");
let todo=JSON.parse(raw.trim());if(!Array.isArray(todo))todo=[todo];
const BUDGET=config.reserveBudget??1000000000;if(!Number.isSafeInteger(BUDGET)||BUDGET<=0||BUDGET>1000000000)throw Error('Invalid quota budget');
let next=0,flight=new Map(),ready=[],done=[],jobs=[],lastAccepted=start-1,err=null;
let history=[];
function reserve(it){return it.reserved??it.bound}
function reserved(){return [...flight.values()].reduce((a,b)=>a+reserve(b),0)}
async function overall(){
 const p={...old,phase:"pipeline",active_batch:lastAccepted,pipeline_budget:BUDGET,pipeline_inflight:[...flight.values()].map(x=>({number:x.number,bound:x.bound,reserved:reserve(x),phase:x.phase})),next_batch:todo[next]?.number??null,completed_through:lastAccepted,updated_at:new Date().toISOString()};
 await py("import pathlib as P,sys,json\nb=P.Path(r'"+B+"');sys.path.insert(0,str(b));import bridge\nbridge.save(b/'spool/relay-state.json',json.loads("+JSON.stringify(JSON.stringify(p))+"))","Обновить состояние трёх потоков");
}
async function upload(item){
 let n=item.number,d=dir(n),name="batch-"+String(n).padStart(3,"0"),plan=B+"\\spool\\queues\\"+P+"\\plan.json";
 let out=await cmd("& "+q(PY)+" -B "+q(B+"\\batch_queue.py")+" stage "+q(plan)+" "+n+"; if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}; & "+q(PY)+" -B "+q(B+"\\batch_transport.py")+" pack "+q(d),true,"Подготовить пакет в потоке передачи");
 let m=out.match(/BATCH_INPUT (\d+) ([0-9a-f]{64})/);if(!m)throw Error(out);
 let input={bytes:Number(m[1]),sha256:m[2]},sidecar=null;
 if(item.pcm){let a=await cmd("& "+q(PY)+" -B "+q(B+"\\pcm_sidecar.py")+" "+q(d),true,"Сжать точный PCM для OGG");let k=a.match(/SIDECAR(?:_EXISTS)? (?:\d+ )?(\d+) ([0-9a-f]{64})/);if(!k)throw Error(a);sidecar={bytes:Number(k[1]),sha256:k[2]};if(input.bytes+sidecar.bytes>item.bound)throw Error("Sidecar exceeds reserved bound")}
 let r=await tools.mcp__codex_apps__google_drive_create_folder({name,parent_folder:ROOT});let id=r.structuredContent?.id;if(!id)throw Error("folder creation");
 let s={...old,active_batch:n,phase:"uploading",batch_folder_id:id,input,sidecar,output:null,active_cell:null,current_verified:0};await save(s);
 r=await tools.mcp__codex_apps__google_drive_upload_file({file_uri:d+"\\batch-input.zip",parent_folder_id:id,mime_type:"application/zip"});input.id=r.structuredContent?.id;if(!input.id)throw Error("input upload failed");await metadata(input.id,id,input);await save(s);
 if(sidecar){r=await tools.mcp__codex_apps__google_drive_upload_file({file_uri:d+"\\pcm-sidecar.zip",parent_folder_id:id,mime_type:"application/zip"});sidecar.id=r.structuredContent?.id;if(!sidecar.id)throw Error("sidecar upload failed");await metadata(sidecar.id,id,sidecar)}
 s.phase="uploaded";await save(s);return s
}
async function compute(s){
 let name="batch-"+String(s.active_batch).padStart(3,"0");
 let c=await mcp("add_code_cell",{cellIndex:33,language:"python",code:"batch_folder=DRIVE/'production-"+P.slice(0,8)+"'/'"+name+"'\nargs=[sys.executable,'-B',str(work/'batch_transport_pcm.py'),'run',str(batch_folder/'batch-input.zip'),'"+s.input.sha256+"',str(batch_folder/'batch-output.zip'),'--weights',str(weights),'--bag',str(bag)]"});await mcp("run_code_cell",{cellId:c.newCellId});
 if(s.sidecar){let x=await mcp("add_code_cell",{cellIndex:34,language:"python",code:"args+=['--pcm-sidecar',str(batch_folder/'pcm-sidecar.zip'),'--pcm-sha','"+s.sidecar.sha256+"']"});await mcp("run_code_cell",{cellId:x.newCellId})}
 let idx=s.sidecar?35:34,active=await mcp("add_code_cell",{cellIndex:idx,language:"python",code:"proc=subprocess.Popen(args,cwd=work,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)\nfor line in proc.stdout: print(line,end='',flush=True)\nprint('EXIT',proc.wait())"});s.active_cell=active.newCellId;s.active_cell_index=idx;s.phase="cloud_running";await save(s);
 await mcp("run_code_cell",{cellId:active.newCellId});
 let v=await waitCell(s);s.output=await findOutput(s.batch_folder_id,v);s.phase="cloud_done";await save(s);return s
}
function startJob(kind,item,fn,arg){const t=Date.now();item.phase=kind;const job={kind,item,promise:null};job.promise=fn(arg).then(value=>({job,value,elapsed:(Date.now()-t)/1000}),error=>({job,error,elapsed:(Date.now()-t)/1000}));jobs.push(job)}
async function report(){let [loc,cloud]=await counts(),s=[...flight.values()].map(x=>"batch "+x.number+": "+x.phase).join("; ");await progress("Verified on PC: "+(loc+cloud)+"/733 ("+loc+" local + "+cloud+" Colab).\nPipeline: "+(s||"empty")+".")}
// Resume already-computed or uploaded work from the previous safe stop, without a duplicate upload.
for(let it of todo){
 let path=dir(it.number)+"\\relay.json";
 let t=await cmd("if(Test-Path -LiteralPath "+q(path)+"){Get-Content -Raw -LiteralPath "+q(path)+"}");
 if(!t.trim())break;
 let s=JSON.parse(t.trim());
 if(s.active_batch!==it.number||s.plan_id!==P)throw Error("Existing per-batch state mismatch");
 if(s.phase==="cloud_done"){it.phase="computed";it.reserved=s.input.bytes+(s.sidecar?.bytes??0)+s.output.bytes;flight.set(it.number,it);done.push(s);next++}
 else if(s.phase==="uploaded"){it.phase="ready";it.reserved=s.input.bytes+(s.sidecar?.bytes??0);flight.set(it.number,it);ready.push(s);next++}
 else throw Error("Existing state needs recovery before admission: "+s.phase);
}
await overall();
while((next<todo.length||jobs.length||ready.length||done.length)&&!err){
 if(!jobs.some(x=>x.kind==="upload")&&next<todo.length&&flight.size<3){
  let it=todo[next],budget=reserved()+it.inputBound;
  if(budget<=BUDGET){next++;it.reserved=it.inputBound;flight.set(it.number,it);startJob("upload",it,upload,it)}
 }
 if(!jobs.some(x=>x.kind==="compute")&&ready.length){let s=ready[0],it=flight.get(s.active_batch);if(reserved()-reserve(it)+it.bound<=BUDGET){ready.shift();it.reserved=it.bound;startJob("compute",it,compute,s)}}
 if(!jobs.some(x=>x.kind==="download")&&done.length){let s=done.shift(),it=flight.get(s.active_batch);startJob("download",it,collect,s)}
 await overall();
 if(!jobs.length){if(next<todo.length)throw Error("Pipeline budget too small");break}
 let e=await Promise.race(jobs.map(x=>x.promise));jobs.splice(jobs.indexOf(e.job),1);
 let it=e.job.item;history.push({batch:it.number,stage:e.job.kind,seconds:e.elapsed,success:!e.error});
 if(e.error){it.phase="error";err=String(e.error);text("Pipeline stage error "+e.job.kind+" "+it.number+": "+err);break}
 if(e.job.kind==="upload"){it.phase="ready";it.reserved=e.value.input.bytes+(e.value.sidecar?.bytes??0);ready.push(e.value)}
 if(e.job.kind==="compute"){it.phase="computed";it.reserved=e.value.input.bytes+(e.value.sidecar?.bytes??0)+e.value.output.bytes;done.push(e.value)}
 if(e.job.kind==="download"){lastAccepted=it.number;flight.delete(it.number)}
 await report();await overall();
}
if(err){
 for(let x of jobs){let res=await x.promise;if(res.error)text("Other stage failed: "+res.error);else{if(x.kind==="download"){lastAccepted=x.item.number;flight.delete(x.item.number)}else{x.item.phase=x.kind==="upload"?"ready":"computed"}history.push({batch:x.item.number,stage:x.kind,seconds:res.elapsed,success:true})}}
 await overall();text("Pipeline paused at safe checkpoint: "+err)
}else{
 let s={...old,phase:"accepted_cleaned",active_batch:lastAccepted,pipeline_history:history};
 await py("import pathlib as P,sys,json\nb=P.Path(r'"+B+"');sys.path.insert(0,str(b));import bridge\nbridge.save(b/'spool/relay-state.json',json.loads("+JSON.stringify(JSON.stringify(s))+"))","Сохранить завершённый конвейер");
 text("PIPELINE_TEST_COMPLETE "+JSON.stringify(history))
}
}
