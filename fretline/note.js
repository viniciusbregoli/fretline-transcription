const notePanel=$("notePanel"),noteView=$("noteView");
let correcting=null;

function recordedNote(n){
  if(n.added)return null;
  return n.played??(n.measured?{...n,slide:0,...n.measured,measured:null}:n);
}

function stretch(values,size,delta=0){
  if(values.length===size&&delta===0)return values;
  return Array.from({length:size},(_,i)=>{
    const at=i*(values.length-1)/Math.max(1,size-1),j=Math.floor(at);
    const left=values[j],right=values[Math.ceil(at)];
    return left==null||right==null?null:Math.round(1000*(left+(right-left)*(at-j)+delta))/1000;
  });
}

function reviseNote(before,t,end,string,fret){
  const midi=openStrings[string-1]+fret;
  const size=Math.max(1,Math.round(end/hop)-Math.round(t/hop));
  const position={t,end,midi,string,fret};
  if(!before)return {...position,added:true,curve:Array(size).fill(midi),bend:0,vibrato:0};
  const n={...before,...position};
  if(before.midi===midi&&before.t===t&&before.end===end)return n;
  // Timing and pitch edits travel with the tab. Keep a separate address in
  // the dry recording for practice and retuning, including after a save.
  if(!before.added&&!before.played){
    const played=recordedNote(before);
    n.played={t:played.t,end:played.end,midi:played.midi,string:played.string,fret:played.fret,...pitchData(played)};
  }
  function resize(source){
    const curve=stretch(source.curve,size,midi-before.midi);
    const ratio=(source.curve.length-1)/Math.max(1,size-1);
    return {...pitchData(source),curve,vibrato:Math.round(source.vibrato*ratio*10)/10};
  }
  Object.assign(n,resize(before));
  if(before.measured)n.measured=resize(before.measured);
  if(before.levels)n.levels=stretch(before.levels,size);
  return n;
}

function noteTime(t){
  return Math.round(t*1000)/1000;
}

function otherPicks(){
  return notes.filter(n=>n!==correcting.before&&(song.lead||n.string===correcting.string));
}

function freeSpan(){
  const s=correcting;
  let start=s.t;
  for(const n of otherPicks()){
    if(n.end<=start)continue;
    if(n.t-start>=.05-1e-7)return [start,n.t];
    start=n.end;
  }
  if(duration-start>=.05-1e-7)return [start,duration];
}

function fitGap(){
  const gap=freeSpan();
  if(!gap)return;
  const s=correcting;
  s.t=gap[0];
  s.length=Math.min(s.length,gap[1]-gap[0]);
  updateNote();
}

function openNote(add){
  if(!independent||notePanel.open||dialog.open||$("import").open)return;
  const focus=document.activeElement===document.body?$("noteOpen"):document.activeElement;
  stopAudition();audio.pause();
  if(editing)setEditing(false);
  const t=audio.currentTime,active=current(t),index=active>=0?active:clamp(latest(t)+1,0,last);
  correcting={index,focus,take:takeSound,media:new Audio(),cursor:clamp(Math.round(t/hop)*hop,0,Math.max(0,duration-.05))};
  notePanel.showModal();
  chooseNote(add);
  $("noteAdd").focus();
}

function closeNote(){
  const {focus}=correcting;
  takeRequest++;
  stopNote();
  correcting=null;
  notePanel.close();
  (focus?.isConnected&&!focus.closest("[hidden]")?focus:$("noteOpen")).focus({preventScroll:true});
}

function chooseNote(add){
  const s=correcting,n=notes[s.index];
  s.remove=false;
  s.before=add?null:n;
  s.t=add?noteTime(s.cursor):n.t;
  s.length=add?Math.min(.25,duration-s.t):n.end-n.t;
  s.string=n.string;s.fret=n.fret;
  if(add&&!song.lead){
    for(let i=0;i<6;i++){
      s.string=(n.string-1+i)%6+1;
      if(!otherPicks().some(m=>s.t<m.end&&m.t<s.t+s.length))break;
    }
  }
  $("noteAdd").firstElementChild.textContent=add?"Edit existing":"Add note";
  $("noteDelete").hidden=add;
  updateNote();
}

function changeNote(field,step){
  const s=correcting;
  if(s.remove)return;
  if(field==="string")s.string=step;
  if(field==="fret")s.fret=clamp(s.fret+step,0,22);
  if(field==="time")s.t=clamp(noteTime(s.t+step),0,duration-s.length);
  if(field==="length")s.length=clamp(noteTime(s.length+step),.05,duration-s.t);
  updateNote();
}

function noteActions(){
  const s=correcting;
  const actions=[
    ["+","Switch between adding and editing",()=>chooseNote(Boolean(s.before)),"noteAdd"],
    ["Esc","Close without applying",closeNote,"noteClose"],
    ["Space","Hear this note",()=>hearNote("noteHear"),"noteHear"],
    ["R","Compare the recording",()=>hearNote("noteOriginal"),"noteOriginal"],
    ["P","Hear the proposed phrase",()=>hearNote("notePhrase"),"notePhrase"],
    ["Enter","Apply this change",commitNote,"noteApply"]
  ];
  if(song.lead)actions.push(["Z","Preview edits on the recorded pluck",()=>toggleTakeSound(s),"noteTake"]);
  if(s.before)actions.push(["Delete",s.remove?"Keep this note":"Remove this note",()=>{
    if(notes.length===1)return;
    s.remove=!s.remove;updateNote();
  },"noteDelete"]);
  if(!s.remove){
    actions.push(["G","Fit this note into the next gap",fitGap,"noteGap"]);
    for(let i=1;i<=6;i++)actions.push([String(i),"Use string "+i,()=>changeNote("string",i),"noteString"+i]);
    for(const [key,label,field,step,id] of [
      ["ArrowDown","Lower fret","fret",-1,"fretDown"],["ArrowUp","Raise fret","fret",1,"fretUp"],
      ["ArrowLeft","Move earlier","time",-.01,"timeDown"],["ArrowRight","Move later","time",.01,"timeUp"],
      ["[","Shorten","length",-.01,"lengthDown"],["]","Lengthen","length",.01,"lengthUp"]
    ]){
      actions.push([key,label,()=>changeNote(field,step),id],
        ["Shift+"+key,label+(field==="fret"?" by one octave":" by 0.1 s"),()=>changeNote(field,step*(field==="fret"?12:10))]);
    }
  }
  return actions;
}

function commitNote(){
  if($("noteApply").disabled)return;
  const {before,index,draft,remove}=correcting;
  const slot=notes.filter((n,i)=>n!==before&&(n.t<draft.t||n.t===draft.t&&(!before||i<index))).length;
  const change={note:before||{},before:before?{index,value:{...before}}:null,after:remove?null:{index:slot,value:draft}};
  if(remove&&song.lead&&!before.added){
    const source=recordedNote(before);
    change.cut=[source.t,source.end];
  }
  closeNote();
  undoStack.push([change]);
  redoStack.length=0;
  applyEdit([change]);
}

function updateNote(typing=false){
  const s=correcting,{before,t,length,string,fret,remove}=s;
  stopNote();
  if(!typing)s.invalid=false;
  const end=before&&t===before.t&&length===before.end-before.t?before.end:Math.min(duration,noteTime(t+length));
  const draft=s.draft=reviseNote(before,t,end,string,fret);
  const conflict=otherPicks().find(n=>n.t<end-1e-7&&t<n.end-1e-7);
  const changed=!before||t!==before.t||end!==before.end||string!==before.string||fret!==before.fret;
  const message=remove?"Apply to remove the pick. You can undo it later.":
    s.invalid?"Enter a fret from 0 to 22 and keep the note within the recording.":
    !slideFits(fret,draft.slide)?"Keep both ends of the slide between frets 1 and 22.":
    conflict?(song.lead?"Lead notes cannot overlap.":"String "+string+" is in use.")+
      " "+nameOf(conflict.midi)+" rings from "+conflict.t.toFixed(2)+" to "+conflict.end.toFixed(2)+" s.":
    draft.vibrato*hop>=.5?"Lengthen this note to preserve the vibrato.":"";
  const blocked=Boolean(message)&&!remove;
  if(!typing){
    $("noteFret").value=fret;
    $("noteTime").value=Number(t.toFixed(3));
    $("noteLength").value=Number(length.toFixed(3));
  }
  $("noteLabel").textContent=remove?"Remove note":before?"Note "+(s.index+1)+" / "+notes.length:"Add note";
  const old=before&&before.midi!==draft.midi?nameOf(before.midi)+" → ":"";
  $("noteTitle").textContent=old+nameOf(draft.midi)+" · String "+string+" · Fret "+fret;
  $("noteMotion").textContent=pitchLabel(draft);
  $("noteTake").hidden=!song.lead;
  $("noteTake").setAttribute("aria-pressed",s.take);
  for(let i=1;i<=6;i++)$("noteString"+i).setAttribute("aria-pressed",string===i);
  $("noteControls").disabled=remove;
  $("noteDelete").disabled=notes.length===1;
  $("noteDelete").setAttribute("aria-pressed",remove);
  $("noteDelete").firstElementChild.textContent=remove?"Keep":"Remove";
  $("noteGap").hidden=remove;
  $("noteGap").disabled=!freeSpan();
  $("noteHear").disabled=remove||s.invalid;
  $("notePhrase").disabled=blocked;
  $("noteApply").disabled=blocked||!remove&&!changed;
  $("noteApply").firstElementChild.textContent=remove?"Remove":before?"Apply":"Insert";
  notePanel.toggleAttribute("data-remove",remove);
  $("noteHint").toggleAttribute("data-warning",blocked||remove);
  $("noteHint").textContent=message||(s.take&&draft.added?"New notes use the tab instrument over the recording.":
    "Drag the note to move it or the right edge to stretch it. Changing string keeps the fret.");
  for(const [,,fn,id] of noteActions())if(id)$(id).onclick=fn;
  drawNote();
}

function drawNote(time){
  const s=correcting,n=s.draft;
  const {w,h,line,label,ctx}=canvas("noteView");
  const width=Math.min(duration,Math.max(1.2,n.end-n.t+.9));
  const from=s.from=s.drag?.from??clamp((n.t+n.end-width)*.5,0,duration-width);
  const until=s.until=s.drag?.until??from+width;
  const scale=s.scale=(w-45)/(until-from);
  const x=t=>30+(t-from)*scale;
  const y=i=>h*.39+(i-1)*(h*.105);
  const px=x(n.t),q=x(n.end);
  for(let i=1;i<=6;i++){
    label(tuning[i-1],15,y(i),dim);
    line(30,y(i),w-15,y(i),"#39423d",.65+i*.14);
  }
  for(let i=0;i<=w-45;i+=2){
    const t=from+i/scale,at=Math.floor(t/duration*song.peaks.length);
    const height=Math.max(.4,(song.peaks[at]||0)*h*.096/loudest);
    line(30+i,h*.21-height,30+i,h*.21+height,t>=n.t&&t<n.end?mint:"#58665f",1.5);
  }
  label(from.toFixed(2)+"s",30,11,dim,10,400,"left");
  label(until.toFixed(2)+"s",w-15,11,dim,10,400,"right");
  const stride=width<2?.25:width<5?.5:Math.ceil(width/8);
  for(let i=Math.ceil(from/stride);i*stride<until;i++){
    const at=x(i*stride);
    line(at,h*.32,at,h-7,"#29302b");
    if(at>92&&at<w-80&&Math.round(stride*scale)<54&&i%2)continue;
    if(at>92&&at<w-80)label(i*stride+"s",at,11,dim,10,400);
  }
  ctx.save();ctx.beginPath();ctx.rect(25,0,w-35,h);ctx.clip();
  for(const m of notes){
    if(m.end<from||m.t>until||m===s.before)continue;
    const on=Math.max(30,x(m.t)),off=Math.min(w-15,x(m.end)),v=y(m.string);
    const conflict=!s.remove&&(song.lead||m.string===n.string)&&m.t<n.end&&n.t<m.end;
    line(on,v,off,v,conflict?"#ce8067":"#4d6557",4);
    if(off-on>=12)label(m.fret,on+7,v,"#d2ddd6",11,600);
  }
  if(s.before){
    const old=s.before,v=y(old.string);
    line(x(old.t),v,x(old.end),v,s.remove?"#f7a18a":"#85988a",6);
  }
  if(!s.remove){
    const v=y(n.string);
    line(px,20,px,h-8,"#9ef3c47f");
    line(q,20,q,h-8,"#9ef3c47f");
    ctx.fillStyle=mint;ctx.beginPath();ctx.roundRect(px,v-9,Math.max(6,q-px),18,4);ctx.fill();
    if(q-px>20)label(n.fret,px+Math.min(14,(q-px)/2),v,"#102017",12,700);
    if(q-px>32)line(q-6,v-4,q-6,v+4,"#49785c",2);
    if(q-px>70&&n.curve.length>1){
      const step=(q-px-40)/(n.curve.length-1);
      const gain=6/n.curve.reduce((peak,m)=>m==null?peak:Math.max(peak,Math.abs(m-n.midi)),.3);
      const y=m=>v-(m-n.midi)*gain;
      line(px+27,v,q-13,v,"#80cda3");
      for(let j=1;j<n.curve.length;j++){
        const a=n.curve[j-1],b=n.curve[j];
        if(a!=null&&b!=null)line(px+27+(j-1)*step,y(a),px+27+j*step,y(b),"#296143",1.3);
      }
    }
  }
  if(time!=null)line(x(time),17,x(time),h-4,gold,1.5);
  ctx.restore();
}

function stopNote(){
  const s=correcting;
  if(!s)return;
  cancelAnimationFrame(s.frame);
  s.media.pause();
  s.media.onended=null;
  if(s.url)URL.revokeObjectURL(s.url);
  s.url=null;
  if(s.playing)$(s.playing).setAttribute("aria-pressed","false");
  s.playing=null;
}

function hearNote(id){
  if($(id).disabled)return;
  const s=correcting,stop=s.playing===id;
  stopNote();drawNote();
  if(stop)return;
  const n=s.draft,solo=id==="noteHear",recording=id==="noteOriginal";
  const from=solo?n.t:s.from,until=solo?n.end:s.until;
  let url=song.audio;
  if(!recording&&s.take){
    const list=solo?[]:notes.filter(m=>m!==s.before);
    const cuts=[...song.cuts||[]];
    if(!s.remove)list.push(n);
    else if(!s.before.added){
      const source=recordedNote(s.before);
      cuts.push([source.t,source.end]);
    }
    const plan={notes:list,cuts,range:[from,until]};
    s.url=url=URL.createObjectURL(playbackWave(retunedTake(takeAudio,true,solo?0:null,null,plan),false));
  }else if(!recording){
    const list=solo?[]:notes.filter(m=>m!==s.before&&m.end>from&&m.t<until);
    if(!s.remove)list.push(n);
    // Render continuing notes from their real attacks, then crop to the visible interval.
    const start=list.reduce((time,m)=>Math.min(time,m.t),from);
    const {samples,rate}=renderTab(list,start,until);
    s.url=url=URL.createObjectURL(playbackWave({samples:samples.subarray(Math.round((from-start)*rate)),rate}));
  }
  const media=s.media=new Audio(url);
  if(recording)media.currentTime=from;
  media.playbackRate=speed;
  s.playing=id;
  $(id).setAttribute("aria-pressed","true");
  function tick(){
    if(correcting!==s||s.media!==media||!s.playing)return;
    const t=(recording?0:from)+media.currentTime;
    if(media.ended||t>=until){stopNote();drawNote();return}
    drawNote(t);s.frame=requestAnimationFrame(tick);
  }
  media.onended=tick;
  media.play().then(tick).catch(error=>{
    if(correcting!==s||s.media!==media||error.name==="AbortError")return;
    stopNote();
    $("noteHint").textContent="Cannot preview the note. Open this file in a browser with audio playback.";
  });
}

for(let i=1;i<=6;i++){
  const button=document.createElement("button"),key=document.createElement("kbd");
  button.id="noteString"+i;
  button.setAttribute("aria-label","String "+i+", "+tuning[i-1]);
  key.textContent=i;
  button.append(tuning[i-1],key);
  $("noteStrings").append(button);
}

for(const id of ["noteTime","noteLength","noteFret"]){
  $(id).oninput=()=>{
    const s=correcting,t=$("noteTime").valueAsNumber,length=$("noteLength").valueAsNumber;
    const fret=$("noteFret").valueAsNumber;
    s.invalid=!(Number.isInteger(fret)&&fret>=0&&fret<=22&&t>=0&&length>=.05&&t+length<=duration+.0005);
    if(!s.invalid)Object.assign(s,{t:noteTime(t),length:noteTime(length),fret});
    updateNote(true);
  };
}

noteView.onpointerdown=e=>{
  const s=correcting;
  if(s.remove||s.drag)return;
  const x=e.clientX-noteView.getBoundingClientRect().left;
  const t=s.from+(x-30)/s.scale;
  const edge=Math.abs(t-s.draft.end)*s.scale<=12&&t>(s.t+s.draft.end)/2;
  const outside=t<s.t-.02||t>s.draft.end+.02;
  s.drag={from:s.from,until:s.until,scale:s.scale,x,t:outside?t:s.t,length:s.length,edge};
  noteView.setPointerCapture(e.pointerId);
  if(outside)changeNote("time",t-s.t);
};

noteView.onpointermove=e=>{
  if(!noteView.hasPointerCapture(e.pointerId))return;
  const s=correcting,d=s.drag;
  if(!d)return;
  const delta=Math.round((e.clientX-noteView.getBoundingClientRect().left-d.x)/d.scale/hop)*hop;
  if(d.edge)changeNote("length",d.length+delta-s.length);
  else changeNote("time",d.t+delta-s.t);
};

noteView.onlostpointercapture=()=>{
  if(!correcting)return;
  correcting.drag=null;drawNote();
};
notePanel.oncancel=e=>{e.preventDefault();closeNote()};
notePanel.onkeydown=e=>{
  if(e.key==="?"||((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==="k")){
    e.preventDefault();e.stopPropagation();$("shortcuts").click();return;
  }
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  if(e.target.tagName==="INPUT"&&e.key!=="Enter")return;
  const key=e.key===" "?"Space":e.key==="="?"+":e.key==="Backspace"?"Delete":
    e.key==="{"?"Shift+[":e.key==="}"?"Shift+]":e.shiftKey&&/^(Arrow|\[|\])/.test(e.key)?"Shift+"+e.key:e.key;
  const action=noteActions().find(a=>a[0].toLowerCase()===key.toLowerCase());
  if(action){
    e.preventDefault();e.stopPropagation();
    if(!e.repeat||/Arrow|\[|\]/.test(key))action[2]();
  }
};
window.addEventListener("resize",()=>{if(notePanel.open)drawNote()});
window.addEventListener("pagehide",stopNote);
