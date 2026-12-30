function sampleCycle(input,at,left,right){
  const k=clamp(Math.floor(at),left+1,right-3),t=clamp(at-k,0,1);
  const a=input[k-1],b=input[k],c=input[k+1],d=input[k+2];
  return b+.5*t*(c-a+t*(2*a-5*b+4*c-d+t*(3*(b-c)+d-a)));
}

// Shift a single voice by reading neighboring cycles of the original recording.
// Before and after each voiced span, keep the pick and the noise between notes.
function retuneNote(input,output,rate,start,stop,measured,target){
  const smooth=t=>t*t*(3-2*t);
  const valid=i=>measured[i]!=null&&target[i]!=null;
  const frame=i=>Math.min(stop,start+Math.round(i*hop*rate));
  let i=0;
  while(i<measured.length){
    if(!valid(i)){i++;continue}
    const from=i;
    while(i<measured.length&&valid(i))i++;
    if(i-from<5)continue;
    const first=frame(from),last=frame(i);
    if(last-first<4)continue;
    let phase=0;
    for(let j=from;j<i;j++){
      const left=frame(j),right=frame(j+1),next=Math.min(j+1,i-1);
      const f=hz(measured[j]),g=hz(target[j]);
      const df=(hz(measured[next])-f)/(right-left),dg=(hz(target[next])-g)/(right-left);
      for(let k=left;k<right;k++){
        const source=f+df*(k-left),desired=g+dg*(k-left);
        // The pitch difference accumulates in cycles. Wrap by one period
        // and crossfade at equal phase so the note keeps its duration.
        phase+=(desired-source)/rate;
        phase-=Math.floor(phase);
        const edge=Math.min((k-first)/rate-.012,(last-1-k)/rate-.005);
        if(edge<=0||phase===0)continue;
        const period=rate/source;
        const ahead=sampleCycle(input,k+phase*period,first,last),behind=sampleCycle(input,k+(phase-1)*period,first,last);
        const shifted=ahead+smooth(phase)*(behind-ahead);
        const wet=smooth(Math.min(1,edge/.015));
        output[k]=input[k]+wet*(shifted-input[k]);
      }
    }
  }
}

function movePluck(input,rate,count,source,target){
  const length=input.length;
  if(length===count){
    const clip=input.slice();
    retuneNote(input,clip,rate,0,count,source.curve,target);
    return clip;
  }
  const clip=new Float32Array(count);
  if(length<4)return clip;
  // Leave the pick and release at their recorded speed. Inside the note,
  // advance the read head by the difference in cycles between the two clocks.
  const edge=Math.min(Math.round(.018*rate),Math.floor(Math.min(length,count)/4));
  const speed=(length-2*edge)/(count-2*edge);
  const sourceHz=source.curve.map(m=>m==null?null:hz(m));
  const targetHz=target.map(m=>m==null?null:hz(m));
  function pitch(row,t){
    const i=Math.min(row.length-1,Math.floor(t)),a=row[i],b=row[Math.min(i+1,row.length-1)];
    if(a==null||b==null)return null;
    return a+(b-a)*Math.min(t-i,1);
  }
  let phase=0,wet=0;
  const frame=rate*hop;
  for(let k=0;k<count;k++){
    const u=k<edge?k:k>=count-edge?length-count+k:edge+(k-edge)*speed;
    const f=pitch(sourceHz,u/frame),g=pitch(targetHz,k/frame);
    const dry=sampleCycle(input,u,0,length);
    if(!f||!g||k<edge||k>=count-edge){clip[k]=dry;phase=wet=0;continue}
    phase+=(g-speed*f)/rate;
    phase-=Math.floor(phase);
    const period=rate/f;
    const ahead=sampleCycle(input,u+phase*period,0,length);
    const behind=sampleCycle(input,u+(phase-1)*period,0,length);
    const weight=phase*phase*(3-2*phase);
    wet=Math.min(1,wet+1/frame,(count-edge-k)/frame,Math.min(u,length-u)/period);
    clip[k]=dry+wet*(ahead+weight*(behind-ahead)-dry);
  }
  return clip;
}

function splicePluck(output,rate,start,stop,clip=null){
  const edge=Math.max(1,Math.round(.004*rate));
  for(let k=Math.max(0,start);k<Math.min(output.length,stop);k++){
    const mix=Math.min(1,(k-start)/edge,(stop-1-k)/edge);
    output[k]+=mix*((clip?.[k-start]??0)-output[k]);
  }
}

function retunedTake(take,expressive,only=null,preview=null,plan=song){
  const {samples,rate}=take;
  const at=t=>Math.min(samples.length,Math.round(t*rate));
  const {notes,cuts}=plan;
  const list=only!==null?[notes[only]]:plan.range?
    notes.filter(n=>n.t<plan.range[1]&&n.end>plan.range[0]):notes;
  const [from,until]=plan.range??(only===null?[0,samples.length/rate]:[notes[only].t,notes[only].end]);
  const offset=at(list.reduce((t,n)=>Math.min(t,n.t),from));
  const end=at(list.reduce((t,n)=>Math.max(t,n.end),until));
  const moved=n=>n.played&&(n.t!==n.played.t||n.end!==n.played.end);
  const inserted=new Map();
  for(const n of list){
    if(!n.added)continue;
    const {samples:pluck,rate:base}=renderTab([n],n.t,n.end,expressive,null,preview);
    const clip=new Float32Array(at(n.end)-at(n.t));
    let peak=.0001;
    for(const value of pluck)peak=Math.max(peak,Math.abs(value));
    const gain=.75*loudest/peak;
    for(let k=0;k<clip.length;k++){
      const pos=k*base/rate,j=Math.floor(pos),f=pos-j;
      clip[k]=gain*((1-f)*(pluck[j]??0)+f*(pluck[j+1]??0));
    }
    inserted.set(n,clip);
  }
  function render(channel){
    const input=channel.subarray(offset,end),output=input.slice();
    // Erase old positions before placing any new ones. Read from the original
    // channel even when two plucks exchange places.
    if(only===null){
      for(const [a,b] of cuts||[])splicePluck(output,rate,at(a)-offset,at(b)-offset);
      for(const n of notes)if(moved(n))splicePluck(output,rate,at(n.played.t)-offset,at(n.played.end)-offset);
    }
    for(const n of list){
      const start=at(n.t)-offset,stop=at(n.end)-offset;
      if(n.added){
        splicePluck(output,rate,start,stop,inserted.get(n));
        continue;
      }
      if(!preview&&expressive&&!n.measured&&!n.played)continue;
      const source=recordedNote(n);
      const target=preview||(expressive?n.curve:Array(n.curve.length).fill(n.midi));
      if(moved(n)){
        const dry=channel.subarray(at(source.t),at(source.end));
        const clip=movePluck(dry,rate,stop-start,source,target);
        splicePluck(output,rate,start,stop,clip);
      }else retuneNote(input,output,rate,start,stop,source.curve,target);
    }
    return output.subarray(at(from)-offset,at(until)-offset);
  }
  return {samples:render(samples),right:take.right&&render(take.right),rate};
}

let takeAudio=null,takeSound=false,takeRequest=0;

function resetTakeSound(){
  takeAudio=null;takeSound=false;takeRequest++;
}

function displayedPitch(index,k){
  if(!takeSound||!notes[index])return pitchAt(index,k);
  const n=notes[index],i=k-Math.round(n.t/hop),source=recordedNote(n);
  if(mode==="original")return source?.curve[k-Math.round(source.t/hop)]??null;
  const original=(n.measured||n).curve[i];
  if(original==null)return null;
  return mode==="tab"?n.midi:n.curve[i]??original;
}

async function toggleTakeSound(editor=null){
  if(!song.lead)return;
  const request=++takeRequest;
  const hint=editor===correcting&&editor?$("noteHint"):editor?$("shapeHint"):$("status");
  if(!takeAudio){
    hint.textContent="Reading the original take…";
    try{
      // Imports may use compressed audio. A player without the importer
      // always contains a mono PCM WAV from recording_data.
      const decoded=canImport?await decodeFile(new Blob([audioBytes(song.audio)]),true):exampleWave(song.audio);
      if(request!==takeRequest)return;
      takeAudio=decoded;
    }catch{
      if(request===takeRequest)hint.textContent="Cannot read the take. Try a 16-bit PCM WAV.";
      return;
    }
  }
  if(editor){
    if(editor===correcting){
      const id=editor.playing;
      editor.take=!editor.take;
      updateNote(true);
      if(id)hearNote(id);
      return;
    }
    if(editor!==shaping)return;
    const playing=!editor.media.paused,time=editor.media.currentTime;
    stopShape();
    editor.take=!editor.take;
    shapeSound();
    updateShape();
    if(playing)playShape(editor.after,time);
    return;
  }
  takeSound=!takeSound;
  if(takeSound&&mode==="original"){
    mode=song.cuts?.length||notes.some(n=>n.measured||n.played||n.added)?"curve":"tab";
    mix="single";
  }
  soundLabels();
  clearRenderedTab();
  hint.textContent=takeSound?"1 Original · 2 Straightened take · 3 Take with your edits":"Playing the tab instrument.";
}
