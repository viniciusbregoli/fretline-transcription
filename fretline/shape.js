const shape=$("shape"),amount=$("shapeAmount");
let shaping=null,copiedPitch=null;

function canShape(note){
  return note.curve?.length>=5;
}

function pitchLabel(note){
  const slide=note.slide?"Slide "+(note.slide>0?"+":"")+note.slide+(Math.abs(note.slide)===1?" fret":" frets"):"";
  const release=note.prebend?"Pre-bend +"+note.prebend+"¢ · Release":"";
  return [slide,release,note.bend?"+"+note.bend+"¢":"",note.vibrato?note.vibrato+" Hz":"",
    note.vibrato&&note.depth?"±"+note.depth+"¢":""].filter(Boolean).join(" · ");
}

function pitchData({curve,bend,vibrato,depth,slide,prebend}){
  return {curve,bend,vibrato,...(depth==null?{}:{depth}),...(slide?{slide}:{}),...(prebend?{prebend}:{})};
}

function sameCurve(a,b){
  return a.length===b.length&&a.every((p,i)=>p===b[i]);
}

function fitPitch(source,destination,gain){
  const tone=source.midi,base=destination.midi;
  const slide=Math.round((source.slide||0)*gain),span=slide?12:4;
  const ratio=(source.curve.length-1)/(destination.curve.length-1);
  let limited=false;
  const curve=destination.curve.map((_,i)=>{
    if(!gain)return base;
    // Resample the offset from the fret, preserving both ends and gaps.
    const at=i*(source.curve.length-1)/(destination.curve.length-1),a=Math.floor(at),b=Math.ceil(at);
    const lo=source.curve[a],hi=source.curve[b];
    if(lo==null||hi==null)return null;
    const delta=(lo-tone+(hi-lo)*(at-a))*gain;
    if(Math.abs(delta)>span)limited=true;
    return Math.round(1000*(base+clamp(delta,-span,span)))/1000;
  });
  const bend=Math.round(source.bend*gain),depth=Math.round((source.depth||0)*gain);
  const prebend=Math.round((source.prebend||0)*gain);
  const vibrato=gain?Math.round(source.vibrato*ratio*10)/10:0;
  return {...pitchData({curve,bend,vibrato,depth,slide,prebend}),limited};
}

function vibratoCycle(note){
  if(!note.vibrato)return;
  const period=1/(note.vibrato*hop),half=Math.floor(period/2);
  if(half<3||note.curve.length<1.8*period)return;
  // Subtract a local mean so the donor's bend and tuning stay behind.
  const offset=note.curve.map((m,i,row)=>{
    if(i<half||i+half>=row.length)return null;
    let sum=0;
    for(let k=i-half;k<=i+half;k++){
      if(row[k]==null)return null;
      sum+=row[k];
    }
    return (m-sum/(2*half+1))*100;
  });
  let start=null,best=null;
  for(let i=1;i<offset.length;i++){
    const a=offset[i-1],b=offset[i];
    if(a==null||b==null){start=null;continue}
    if(a>0||b<=0)continue;
    // A positive zero crossing on both sides gives a continuous loop.
    const stop=i-b/(b-a),width=stop-start;
    if(start!=null&&Math.abs(width-period)<period*.25){
      const wave=Array.from({length:65},(_,k)=>{
        if(k===0||k===64)return 0;
        const at=start+k*width/64,j=Math.floor(at);
        return offset[j]+(at-j)*(offset[j+1]-offset[j]);
      });
      const depth=(Math.max(...wave)-Math.min(...wave))/2;
      const balance=Math.min(Math.max(...wave),-Math.min(...wave));
      if(depth>2&&balance>depth*.35){
        const size=note.depth?Math.abs(Math.log(depth/note.depth)):1/depth;
        const cost=size+4*Math.abs(1-width/period);
        if(!best||cost<best.cost)best={cost,depth:note.depth||Math.round(depth),wave:wave.map(v=>v/depth)};
      }
    }
    start=stop;
  }
  return best;
}

function addVibrato(note,cycle,rate,depth){
  if(!depth)return pitchData(note);
  const span=note.slide?12:4;
  let limited=false;
  const curve=note.curve.map((m,i,row)=>{
    if(m==null)return null;
    const phase=(i*hop*rate%1)*64,j=Math.floor(phase);
    const value=cycle.wave[j]+(phase-j)*(cycle.wave[j+1]-cycle.wave[j]);
    const fade=Math.min(1,i*hop/.09,(row.length-1-i)*hop/.05);
    const delta=m-note.midi+fade*depth*value/100;
    if(Math.abs(delta)>span)limited=true;
    return Math.round(1000*(note.midi+clamp(delta,-span,span)))/1000;
  });
  return {...pitchData(note),curve,vibrato:rate,depth,limited};
}

function openShape(requested,reply){
  if(shape.open||dialog.open||$("import").open)return;
  const active=requested??current(audio.currentTime);
  const indices=[];
  notes.forEach((n,i)=>{if(canShape(n))indices.push(i)});
  if(!indices.length)return;
  const focus=document.activeElement===document.body?$("shapeOpen"):document.activeElement;
  let at=indices.indexOf(active);
  if(at<0)at=indices.findIndex(i=>end(i)>audio.currentTime);
  if(at<0)at=indices.length-1;
  stopAudition();audio.pause();
  shaping={indices,at,focus,reply,media:new Audio(),after:true,take:takeSound};
  shape.showModal();
  chooseShape(0);
  $("shapeBefore").focus();
}

function stopShape(){
  const s=shaping;
  if(!s)return;
  cancelAnimationFrame(s.frame);
  s.media.pause();s.media.onended=null;
  if(s.url)URL.revokeObjectURL(s.url);
  s.url=null;
  $("shapeBefore").setAttribute("aria-pressed","false");
  $("shapeAfter").setAttribute("aria-pressed","false");
  if(shape.open&&s.draft)plotShape();
}

function closeShape(){
  const {focus,reply}=shaping;
  takeRequest++;
  stopShape();
  shaping=null;
  shape.close();
  if(reply)choosePractice(0);
  (focus?.isConnected&&!focus.closest("[hidden]")?focus:$("shapeOpen")).focus({preventScroll:true});
}

function chooseShape(step){
  const s=shaping;
  if(step&&s.reply)return;
  const at=s.at+step;
  if(at<0||at>=s.indices.length)return;
  stopShape();
  s.at=at;s.index=s.indices[at];
  const n=notes[s.index];
  $("shapePrevious").disabled=Boolean(s.reply)||at===0;
  $("shapeNext").disabled=Boolean(s.reply)||at===s.indices.length-1;
  $("shapeTitle").textContent=nameOf(n.midi)+" · String "+n.string+" · Fret "+n.fret;
  $("shapeDuration").textContent=(n.end-n.t).toFixed(2)+" s";
  shapeSound();
  $("shapeLoop").setAttribute("aria-pressed",s.media.loop);
  $("shapePaste").disabled=!copiedPitch;
  shapeSource(s.reply||n,s.reply?"Your take":"This note");
}

function shapeSound(){
  $("shapeTake").hidden=!song.lead;
  $("shapeTake").setAttribute("aria-pressed",shaping.take);
  $("shapeSound").textContent=shaping.take?"Original tone":useSamples?"Sampled guitar":"Synth";
}

function shapeSource(note,name){
  const s=shaping;
  s.source=note;s.name=name;
  const n=notes[s.index];
  s.cycle=!n.vibrato&&note.vibrato*n.curve.length*hop>=2?vibratoCycle(note):null;
  $("shapeLayer").hidden=!s.cycle;
  shapeControls(false);
}

function shapeControls(layer){
  const s=shaping,note=s.source;
  s.layer=layer;
  s.slide=Boolean(!layer&&note.slide);
  const height=note.prebend||note.bend;
  s.unit=layer?s.cycle.depth:s.slide?Math.abs(note.slide):height||note.depth||100;
  s.cents=Boolean(layer||height||note.depth);
  amount.max=s.slide?11:layer?Math.max(100,s.unit):height?400:note.depth?Math.max(100,note.depth):250;
  amount.value=s.unit;
  $("shapeLayer").setAttribute("aria-pressed",layer);
  $("shapeFlat").firstElementChild.textContent=layer?"No vibrato":"Straight";
  $("amountLabel").textContent=s.slide?"Slide distance":layer?"Added vibrato depth":note.prebend?"Pre-bend height":
    note.bend?"Bend height":note.depth?"Vibrato depth":"Pitch movement";
  $("shapeHalf").hidden=$("shapeWhole").hidden=layer||!height;
  updateShape();
}

function updateShape(){
  const s=shaping,n=notes[s.index],gain=Number(amount.value)/s.unit;
  const playing=!s.media.paused&&s.after,time=playing?s.media.currentTime:0;
  if(playing)stopShape();
  const measured=n.measured||n;
  // An unmodified note should round-trip exactly, including unvoiced frames.
  if(s.layer)s.draft=addVibrato(n,s.cycle,s.source.vibrato,+amount.value);
  else s.draft=gain===1&&(s.source===n||s.source.curve===measured.curve)?
    pitchData(s.source):fitPitch(s.source,n,gain);
  const draft=s.draft;
  const frets=Number(amount.value)===1?" fret":" frets";
  $("amountReadout").textContent=amount.value+(s.slide?frets:s.cents?"¢":"%");
  amount.setAttribute("aria-valuetext",amount.value+(s.slide?frets:s.cents?" cents":" percent"));
  $("shapeMotion").textContent=pitchLabel(draft)||(gain?"Pitch curve":"Straight");
  const same=sameCurve(draft.curve,n.curve);
  const tooFast=draft.vibrato*hop>=.5;
  const missing=!draft.curve.some(p=>p!=null);
  const offNeck=motionConflict(n.fret,draft);
  const invalid=tooFast||missing||draft.limited||offNeck;
  $("shapeApply").disabled=same||invalid;
  $("shapeCopy").disabled=invalid;
  $("shapeAfter").disabled=invalid;
  const target=s.source.midi===n.midi?"":nameOf(s.source.midi)+" to "+nameOf(n.midi)+" · ";
  const fit=s.layer||s.source.curve.length===n.curve.length?"":" Fitted to this note’s duration.";
  $("shapeHint").textContent=tooFast?"This note is too short to preserve the vibrato. Try a longer note.":
    missing?"There is no measured pitch in this selection. Try copying a different curve.":
    offNeck?offNeck+" Try another string.":
    draft.limited?"Reduce the amount to stay within the MIDI range of ±"+(draft.slide?1200:400)+"¢.":
    s.layer?"Repeating one measured cycle at "+s.source.vibrato+" Hz over the existing pitch.":
    s.name+" · "+target+(same?"Copy this pitch to try it on another note.":"Preview only. Apply to change the tab.")+fit;
  for(const [,,fn,id]of shapeActions())if(id)$(id).onclick=fn;
  plotShape();
  if(playing)playShape(true,time);
}

function plotShape(time){
  const s=shaping,n=notes[s.index];
  const {w,h,line,label,dot}=canvas("shapePlot");
  const left=51,bottom=h-23;
  const values=curve=>curve.map(m=>m==null?null:100*(m-n.midi));
  const before=values(n.curve),after=values(s.draft.curve);
  let min=-12,max=12;
  for(const row of [before,after])for(const v of row)if(v!=null){
    min=Math.min(min,v);max=Math.max(max,v);
  }
  const step=max-min>500?100*Math.ceil((max-min)/500):max-min>180?100:max-min>79?50:max-min>40?20:10;
  const low=Math.floor(min/step)*step,high=Math.ceil(max/step)*step;
  const x=i=>left+(w-left-14)*i/(before.length-1);
  const y=v=>14+(bottom-14)*(high-v)/(high-low);
  for(let c=low;c<=high;c+=step){
    line(left,y(c),w-14,y(c),c?grid:"#536158");
    label((c>0?"+":"")+c+"¢",left-8,y(c),dim,10,400,"right");
  }
  const marks=w<380?3:5;
  for(let j=0;j<=marks;j++){
    const i=j*(before.length-1)/marks;
    label(Number((i*hop).toFixed(2))+"s",x(i),h-10,dim,10,400,j===marks?"right":"center");
  }
  for(const [row,color,width]of [[before,"#8b9a93",1.6],[after,mint,2.2]]){
    for(let i=1;i<row.length;i++)if(row[i-1]!=null&&row[i]!=null){
      line(x(i-1),y(row[i-1]),x(i),y(row[i]),color,width);
    }
  }
  if(time!=null){
    const i=Math.min(time/hop,after.length-1);
    line(x(i),3,x(i),bottom,"#f5f4e988");
    const v=(s.after?after:before)[Math.round(i)];
    if(v!=null)dot(x(i),y(v),4,gold);
  }
}

function playShape(after,time=0){
  if(after&&$("shapeAfter").disabled)return;
  const s=shaping,media=s.media;
  const pause=!media.paused&&after===s.after;
  stopShape();
  if(pause)return;
  s.after=after;
  const preview=after?s.draft.curve:null;
  const data=s.take?retunedTake(takeAudio,true,s.index,preview):synthesize(true,s.index,null,preview);
  s.url=URL.createObjectURL(playbackWave(data,!s.take));
  media.src=s.url;
  media.currentTime=time;
  $(after?"shapeAfter":"shapeBefore").setAttribute("aria-pressed","true");
  function animate(){
    if(shaping!==s||media.paused)return;
    plotShape(media.currentTime);
    s.frame=requestAnimationFrame(animate);
  }
  media.onended=stopShape;
  media.play().then(animate).catch(error=>{
    if(shaping===s&&error.name!=="AbortError"){
      stopShape();
      $("shapeHint").textContent="Preview unavailable. Open the studio in a browser with audio playback.";
    }
  });
}

function copyPitch(){
  const s=shaping;
  if($("shapeCopy").disabled)return;
  copiedPitch={midi:notes[s.index].midi,...pitchData(s.draft)};
  $("shapePaste").disabled=false;
  $("shapeHint").textContent="Copied the pitch of "+nameOf(copiedPitch.midi)+". Select another note and press V to try it.";
}

function applyPitch(){
  if($("shapeApply").disabled)return;
  const {index,draft}=shaping,n=notes[index];
  const before={...pitchData(n),measured:n.measured};
  const measured=n.measured||pitchData(n);
  const after=sameCurve(draft.curve,measured.curve)?measured:{...pitchData(draft),measured};
  const change=[{index,pitch:true,before,after}];
  undoStack.push(change);
  redoStack.length=0;
  applyEdit(change);
  closeShape();
  selectNote(index);
}

function shapeActions(){
  const s=shaping,n=notes[s.index];
  const set=value=>{amount.value=value;updateShape()};
  const actions=[
    ["1","Hear the current tab",()=>playShape(false),"shapeBefore"],
    ["2","Hear the edited note",()=>playShape(true),"shapeAfter"],
    ["Space","Listen or stop",()=>playShape(s.after)],
    ["L","Repeat this note",()=>{
      s.media.loop=!s.media.loop;$("shapeLoop").setAttribute("aria-pressed",s.media.loop);
    },"shapeLoop"],
    ["M","Restore measured pitch",()=>shapeSource({midi:n.midi,...(n.measured||n)},"As played"),"shapeRestore"],
    ["0",s.layer?"Remove added vibrato":"Play straight",()=>set(0),"shapeFlat"],
    ["-","Decrease amount",()=>set(+amount.value-(s.slide?1:5))],
    ["+","Increase amount",()=>set(+amount.value+(s.slide?1:5))],
    ["C","Copy this pitch",copyPitch,"shapeCopy"],
    ["V","Use copied pitch",()=>{if(copiedPitch)shapeSource(copiedPitch,"Copied pitch")},"shapePaste"],
    ["Enter","Apply pitch to this note",applyPitch,"shapeApply"],
    ["Esc","Close without applying",closeShape,"shapeClose"]
  ];
  if(song.lead)actions.push(["Z","Preview using the recorded guitar",()=>toggleTakeSound(s),"shapeTake"]);
  if(!s.reply)actions.push(["J","Previous note",()=>chooseShape(-1),"shapePrevious"],
    ["K","Next note",()=>chooseShape(1),"shapeNext"]);
  if(s.cycle)actions.push(["A","Layer the vibrato at its original rate",()=>shapeControls(!s.layer),"shapeLayer"]);
  if((s.source.bend||s.source.prebend)&&!s.layer)actions.push(["H","Half step bend",()=>set(100),"shapeHalf"],
    ["W","Whole step bend",()=>set(200),"shapeWhole"]);
  return actions;
}

amount.oninput=updateShape;
shape.oncancel=e=>{e.preventDefault();closeShape()};
shape.onkeydown=e=>{
  if(e.key==="?"||((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==="k")){
    e.preventDefault();e.stopPropagation();$("shortcuts").click();return;
  }
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  const key=e.key===" "?"Space":e.key==="="?"+":e.key;
  const action=shapeActions().find(a=>a[0].toLowerCase()===key.toLowerCase());
  if(action){e.preventDefault();e.stopPropagation();if(!e.repeat||["+","-"].includes(key))action[2]()}
};
window.addEventListener("resize",()=>{if(shape.open)plotShape()});
window.addEventListener("pagehide",stopShape);
