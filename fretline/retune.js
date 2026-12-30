// Shift a single voice by reading neighboring cycles of the original recording.
// Before and after each voiced span, keep the pick and the noise between notes.
function retuneNote(input,output,rate,start,stop,measured,target){
  function sample(at,left,right){
    const k=clamp(Math.floor(at),left+1,right-3),t=clamp(at-k,0,1);
    const a=input[k-1],b=input[k],c=input[k+1],d=input[k+2];
    return b+.5*t*(c-a+t*(2*a-5*b+4*c-d+t*(3*(b-c)+d-a)));
  }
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
        const ahead=sample(k+phase*period,first,last),behind=sample(k+(phase-1)*period,first,last);
        const shifted=ahead+smooth(phase)*(behind-ahead);
        const wet=smooth(Math.min(1,edge/.015));
        output[k]=input[k]+wet*(shifted-input[k]);
      }
    }
  }
}

function retunedTake(take,expressive,only=null,preview=null){
  const {samples,rate}=take;
  const offset=only===null?0:Math.round(notes[only].t*rate);
  const end=only===null?samples.length:Math.round(notes[only].end*rate);
  function render(channel){
    const input=channel.subarray(offset,end),output=input.slice();
    for(let i=only??0;i<(only===null?notes.length:only+1);i++){
      const n=notes[i];
      if(!preview&&expressive&&!n.measured)continue;
      const measured=(n.measured||n).curve;
      const target=preview||(expressive?n.curve:Array(measured.length).fill(n.midi));
      const start=Math.round(n.t*rate)-offset;
      const stop=Math.min(input.length,Math.round(n.end*rate)-offset);
      retuneNote(input,output,rate,start,stop,measured,target);
    }
    return output;
  }
  return {samples:render(samples),right:take.right&&render(take.right),rate};
}

let takeAudio=null,takeSound=false,takeRequest=0;

function resetTakeSound(){
  takeAudio=null;takeSound=false;takeRequest++;
}

function displayedPitch(index,k){
  if(!takeSound||!notes[index])return pitchAt(index,k);
  const n=notes[index],i=k-Math.round(n.t/hop),original=(n.measured||n).curve[i];
  if(original==null||mode==="original")return original;
  return mode==="tab"?n.midi:n.curve[i]??original;
}

async function toggleTakeSound(editor=null){
  if(!song.lead)return;
  const request=++takeRequest;
  const hint=editor?$("shapeHint"):$("status");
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
    mode=notes.some(n=>n.measured)?"curve":"tab";
    mix="single";
  }
  soundLabels();
  clearRenderedTab();
  hint.textContent=takeSound?"1 Original · 2 Straightened take · 3 Take with your edits":"Playing the tab instrument.";
}
