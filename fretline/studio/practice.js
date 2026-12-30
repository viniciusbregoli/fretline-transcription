const practice=$("practice");
let practiceState=null;

function hasTarget(note){
  return recordedNote(note)?.curve?.filter(m=>m!=null).length>=12;
}

function comparePitch(target,reply){
  // Keep the player's timing. Align picks, without stretching either curve or
  // removing tuning errors. A missing response counts against the hit rate.
  let total=0,both=0,hits=0,error=0;
  const rows=[];
  for(let i=0;i<Math.max(target.curve.length,reply.curve.length);i++){
    const reference=target.curve[i],attempt=reply.curve[i];
    const delta=reference==null||attempt==null?null:100*(attempt-reference);
    const scored=i>=2&&i<target.curve.length-1&&reference!=null;
    if(scored){
      total++;
      if(delta!=null){
        both++;
        error+=Math.abs(delta);
        if(Math.abs(delta)<=20+1e-7)hits++;
      }
    }
    rows.push({reference,attempt,delta,scored});
  }
  return {rows,score:Math.round(100*hits/total),coverage:Math.round(100*both/total),
    mean:both?error/both:null};
}

function practiceActions(){
  const result=[
    ["1","Listen to the recording",()=>playPractice(false),"playTarget"],
    ["2","Listen to the comparison",()=>playPractice(true),"playAttempt"],
    ["Space","Play or pause",()=>playPractice(practiceState.other)],
    ["J","Previous measured note",()=>choosePractice(-1),"practicePrevious"],
    ["K","Next measured note",()=>choosePractice(1),"practiceNext"],
    ["S","Change listening speed",practiceSpeed,"practiceSpeed"],
    ["N","Record this note",()=>openRecording(null,false,true,true),"recordAttempt"],
    ["O","Compare a local recording",()=>openRecording(null,false,false,true),"chooseAttempt"],
    ["C","Export the comparison as CSV",comparisonCSV,"saveComparison"],
    ["Esc","Leave pitch practice",closePractice,"practiceClose"]
  ];
  if(practiceState?.reply)result.push(
    ["U","Switch between your take and straight tab",swapComparison,"switchComparison"],
    ["X","Transfer the pitch of your take to the tab",transferAttempt,"useAttempt"]);
  return result;
}

function transferAttempt(){
  stopPractice();
  openShape(practiceState.indices[practiceState.at],practiceState.reply.note);
}

function openPractice(){
  if(practice.open||importer.open)return;
  stopAudition();
  audio.pause();
  const indices=[];
  notes.forEach((n,i)=>{if(hasTarget(n))indices.push(i)});
  if(!indices.length)return;
  const active=current(audio.currentTime);
  let at=indices.indexOf(active);
  if(at<0)at=indices.findIndex(i=>end(i)>audio.currentTime);
  if(at<0)at=indices.length-1;
  const focus=document.activeElement===document.body?$("practiceOpen"):document.activeElement;
  practiceState={indices,at,focus,media:new Audio(),speed:1,other:false,reply:null,replies:new Map()};
  practice.showModal();
  choosePractice(0);
  $("playTarget").focus();
}

function stopPractice(){
  if(!practiceState)return;
  const state=practiceState;
  state.media.pause();
  cancelAnimationFrame(state.animation);
  for(const id of ["playTarget","playAttempt"])$(id).setAttribute("aria-pressed","false");
  if(practice.open)plotPractice();
}

function clearPracticeAudio(){
  stopPractice();
  const state=practiceState;
  state.media.removeAttribute("src");
  if(state.tab)URL.revokeObjectURL(state.tab.url);
  state.tab=state.reply=null;
  state.other=false;
}

function closePractice(){
  const focus=practiceState.focus;
  clearPracticeAudio();
  for(const reply of practiceState.replies.values())URL.revokeObjectURL(reply.url);
  practiceState=null;
  practice.close();
  (focus?.isConnected?focus:$("practiceOpen")).focus({preventScroll:true});
}

function choosePractice(direction){
  const state=practiceState,next=state.at+direction;
  if(next<0||next>=state.indices.length)return;
  clearPracticeAudio();
  state.at=next;
  const i=state.indices[next],entry=notes[i];
  // The comparison still plays the recording after edits to the tab.
  const n=recordedNote(entry);
  state.target={url:song.audio,note:n};
  state.tab={url:URL.createObjectURL(playbackWave(synthesize(false,i))),
    note:{t:0,end:entry.end-entry.t,midi:entry.midi,curve:Array(entry.curve.length).fill(entry.midi)}};
  state.reply=state.replies.get(i);
  state.comparison=state.reply||state.tab;
  $("practiceTitle").textContent=nameOf(n.midi)+" · String "+n.string+" · Fret "+n.fret;
  $("practiceMotion").textContent=tag(n)||clock(n.t);
  $("practicePrevious").disabled=next===0;
  $("practiceNext").disabled=next===state.indices.length-1;
  setPracticeSpeed();
  describePractice();
}

function compareRecording(file,data){
  // Choose a note on its own duration. Picking the closest pitch would hide misses.
  const usable=data.notes.filter(hasTarget);
  if(!usable.length)throw new Error("Play one note and let it ring for longer.");
  const note=usable.reduce((a,b)=>a.end-a.t>=b.end-b.t?a:b);
  const state=practiceState;
  if(state.reply)URL.revokeObjectURL(state.reply.url);
  state.reply={note,url:URL.createObjectURL(file),count:data.notes.length};
  state.replies.set(state.indices[state.at],state.reply);
  state.comparison=state.reply;
  state.other=true;
  state.resume=0;
  describePractice();
}

function swapComparison(){
  const state=practiceState;
  if(!state.reply)return;
  stopPractice();
  state.comparison=state.comparison===state.tab?state.reply:state.tab;
  state.other=true;
  state.resume=0;
  describePractice();
}

function bendTiming(note){
  const start=note.curve.slice(0,10).filter(p=>p!=null).sort((a,b)=>a-b);
  if(start.length<3)return [-1,-1];
  const half=start[Math.floor(start.length/2)]+(note.prebend?-note.prebend:note.bend)/200;
  // Look for a sustained crossing, so one pitch spike cannot set the timing.
  function crossing(from,up){
    let streak=0;
    for(let i=from;i<note.curve.length;i++){
      const p=note.curve[i];
      streak=p!=null&&(p>=half)===up?streak+1:0;
      if(streak===4)return i-3;
    }
    return -1;
  }
  if(note.prebend)return [-1,crossing(0,false)];
  const rise=crossing(0,true);
  return [rise,rise<0?-1:crossing(rise+4,false)];
}

function slideLanding(note){
  const target=note.midi+note.slide;
  let frames=0;
  for(let i=0;i<note.curve.length;i++){
    const m=note.curve[i];
    frames=m!=null&&Math.abs(m-target)<.45?frames+1:0;
    if(frames===4)return i-3;
  }
  return -1;
}

function practiceHint(target,other,metrics){
  const state=practiceState;
  if(state.comparison===state.tab)
    return "The gold line is the written note held at a fixed pitch. Record your own version to compare it with the performance.";
  const intro=state.reply.count>1?"Using the longest of "+state.reply.count+" notes. ":"";
  if(target.prebend){
    const end=nameOf(target.midi);
    if(!other.prebend)return intro+"Bend before picking, then release to "+end+".";
    if(other.midi!==target.midi)return intro+"Aim to finish on "+end+". Your release ended on "+nameOf(other.midi)+".";
    const difference=other.prebend-target.prebend;
    if(Math.abs(difference)>20)return intro+"Your pre-bend was "+Math.abs(difference)+"¢ "+
      (difference>0?"higher":"lower")+" than the recorded rise.";
    const a=bendTiming(target)[1],b=bendTiming(other)[1],delay=10*(b-a);
    if(a<0||b<0)return intro+"Hold the release until "+end+" rings.";
    if(Math.abs(delay)>=60)return intro+"You released halfway to "+end+" about "+Math.abs(delay)+" ms "+
      (delay>0?"late.":"early.");
    return intro+"The pre-bend was within 20¢ and the release within 50 ms of the recording.";
  }
  if(other.midi!==target.midi)
    return intro+"You started on "+nameOf(other.midi)+". Aim for "+nameOf(target.midi)+" before following the pitch.";
  if(metrics.coverage<85)
    return intro+"Your pitch was audible for "+metrics.coverage+"% of the target. Let the note ring through the end.";
  const attack=metrics.rows.slice(2,12).map(row=>row.delta).filter(x=>x!=null).sort((a,b)=>a-b);
  const offset=attack[Math.floor(attack.length/2)];
  if(attack.length>=5&&Math.abs(offset)>20)
    return intro+"You started about "+Math.round(Math.abs(offset))+"¢ "+(offset>0?"sharp":"flat")+
      " compared with the recording. Check the starting pitch before matching the movement.";
  if(target.slide){
    const goal=nameOf(target.midi+target.slide);
    const move="Slide from fret "+target.fret+" to "+(target.fret+target.slide)+" on string "+target.string+".";
    if(!other.slide)return intro+"No clear slide detected. "+move;
    if(other.slide!==target.slide)return intro+"Aim for "+goal+" at the end. "+move;
    const a=slideLanding(target),b=slideLanding(other),delay=10*(b-a);
    if(a<0||b<0)return intro+"Hold "+goal+" at the end of the slide.";
    if(Math.abs(delay)>=60)return intro+"You reached "+goal+" about "+Math.abs(delay)+" ms "+(delay>0?"late.":"early.");
    return intro+"You reached "+goal+" within 50 ms of the recorded slide.";
  }
  if(target.bend){
    const difference=other.bend-target.bend;
    if(!other.bend)return intro+"No clear rise detected. Start on "+nameOf(target.midi)+" and raise it about "+target.bend+"¢.";
    if(Math.abs(difference)<=20){
      const recorded=bendTiming(target),played=bendTiming(other);
      for(let j=0;j<2;j++){
        if(recorded[j]<0||played[j]<0)continue;
        const delay=10*(played[j]-recorded[j]);
        if(Math.abs(delay)>=60)return intro+"You reached the halfway point of the "+(j?"release":"bend")+
          " about "+Math.abs(delay)+" ms "+(delay>0?"late.":"early.");
      }
    }
    return intro+"Your bend rose "+other.bend+"¢, "+(Math.abs(difference)<=5?
      "within 5¢ of the recorded rise.":Math.abs(difference)+"¢ "+(difference<0?"below":"above")+" the recorded rise.");
  }
  if(target.vibrato){
    if(!other.vibrato)return intro+"No steady oscillation detected. Try matching the "+target.vibrato+" Hz motion.";
    return intro+"Your motion is "+other.vibrato+" Hz at ±"+other.depth+"¢. Compare the spacing and height of the waves.";
  }
  return intro+"The score includes timing after the pick. Missing pitch samples count against it.";
}

function describePractice(){
  const state=practiceState,reference=state.target.note,other=state.comparison.note;
  const tab=state.comparison===state.tab;
  const metrics=state.metrics=comparePitch(reference,other);
  $("matchScore").textContent=metrics.score+"%";
  $("matchCoverage").textContent=metrics.coverage+"%";
  $("matchError").textContent=metrics.mean==null?"n/a":Math.round(metrics.mean)+"¢";
  $("practiceOther").textContent=$("playAttempt").firstElementChild.textContent=tab?"Straight tab":"Your take";
  $("practiceHint").textContent=practiceHint(reference,other,metrics);
  $("switchComparison").hidden=!state.reply;
  $("useAttempt").hidden=!state.reply;
  $("switchComparison").firstElementChild.textContent=tab?"Show your take":"Show straight tab";
  for(const [,,action,id] of practiceActions())if(id)$(id).onclick=action;
  state.resume=0;
  plotPractice();
}

function comparisonCSV(){
  const {metrics,comparison,tab}=practiceState;
  const number=value=>value==null?"":value.toFixed(3);
  const rows=metrics.rows.map(({reference,attempt,delta,scored},i)=>
    [(i/100).toFixed(2),number(reference),number(attempt),number(delta),Number(scored)].join(","));
  const label=comparison===tab?"fixed_tab_midi":"take_midi";
  saveRows("comparison.csv",["time_since_pick_s,reference_midi,"+label+",difference_cents,scored",...rows]);
}

function plotPractice(playhead=null){
  const state=practiceState;
  if(!state?.metrics||!practice.open)return;
  const {ctx,w,h,line,dot,label}=canvas("practicePlot");
  const {rows}=state.metrics,base=state.target.note.midi;
  const cents=m=>100*(m-base);
  let low=-30,high=30;
  for(const {reference,attempt} of rows){
    for(const p of [reference,attempt]){
      if(p==null)continue;
      low=Math.min(low,cents(p)-24);high=Math.max(high,cents(p)+24);
    }
  }
  const step=[20,25,50,100,200,500,1000,2000].find(v=>(high-low)/v<=(h<195?5:7));
  const left=53,right=w-20,top=18,bottom=h-32;
  const sx=i=>left+(right-left)*i/(rows.length-1);
  const sy=c=>bottom-(bottom-top)*(c-low)/(high-low);
  for(let c=Math.ceil(low/step)*step;c<=high;c+=step){
    line(left,sy(c),right,sy(c),c===0?"#52625a":grid);
    label((c>0?"+":"")+c+"¢",left-9,sy(c),dim,10,400,"right");
  }
  const length=(rows.length-1)/100;
  const tick=[.1,.25,.5,1,2,5,10,15,30,60,120,300].find(v=>length/v<=(w<440?4:7))||length/4;
  for(let t=0;t<=length+.0001;t+=tick){
    const x=sx(t*100);
    line(x,top,x,bottom,grid);
    label(Number(t.toFixed(2))+"s",x,h-14,dim,10);
  }
  // The band follows only voiced target frames. Silence is left blank.
  for(let i=0;i<rows.length;i++){
    const m=rows[i].reference;
    if(m==null)continue;
    ctx.fillStyle="#9ef3c41e";
    ctx.fillRect(sx(i),sy(cents(m)+20),Math.max(1,sx(i+1)-sx(i)+.25),sy(-20)-sy(20));
  }
  for(const [key,color] of [["reference",mint],["attempt",gold]]){
    ctx.beginPath();
    for(let i=0;i<rows.length;i++){
      const m=rows[i][key];
      if(m==null)continue;
      const x=sx(i),y=sy(cents(m));
      if(i===0||rows[i-1][key]==null)ctx.moveTo(x,y);
      else ctx.lineTo(x,y);
    }
    ctx.lineWidth=key==="reference"?2.4:1.9;
    ctx.setLineDash(key==="attempt"&&state.comparison===state.tab?[6,5]:[]);
    ctx.strokeStyle=color;ctx.stroke();ctx.setLineDash([]);
  }
  if(playhead!=null){
    const i=clamp(Math.round(playhead*100),0,rows.length-1);
    line(sx(i),top,sx(i),bottom,"#f3f6eeaa");
    for(const [key,color] of [["reference",mint],["attempt",gold]]){
      if(rows[i][key]!=null)dot(sx(i),sy(cents(rows[i][key])),3.5,color);
    }
  }
}

function setPracticeSpeed(){
  practiceState.media.playbackRate=practiceState.speed;
  $("practiceSpeed").firstElementChild.textContent=practiceState.speed+"×";
}

function practiceSpeed(){
  practiceState.speed=practiceState.speed===1?.75:practiceState.speed===.75?.5:1;
  setPracticeSpeed();
}

function playPractice(other){
  const state=practiceState,{media}=state;
  const part=other?state.comparison:state.target;
  const {t,end}=part.note;
  if(!media.paused&&state.other===other){
    state.resume=clamp(media.currentTime-t,0,end-t);
    stopPractice();
    return;
  }
  stopPractice();
  if(state.other!==other)state.resume=0;
  state.other=other;
  if(media.src!==part.url)media.src=part.url;
  media.currentTime=t+state.resume;
  setPracticeSpeed();
  $(other?"playAttempt":"playTarget").setAttribute("aria-pressed","true");
  function update(){
    if(practiceState!==state||media.paused)return;
    if(media.currentTime>=end){state.resume=0;stopPractice();return}
    plotPractice(media.currentTime-t);
    state.animation=requestAnimationFrame(update);
  }
  media.onended=()=>{if(practiceState===state){state.resume=0;stopPractice()}};
  media.play().then(update).catch(error=>{
    if(practiceState===state&&error.name!=="AbortError"){
      stopPractice();
      $("practiceHint").textContent="Playback failed. Open the studio in a browser that supports this recording.";
    }
  });
}

practice.oncancel=e=>{e.preventDefault();closePractice()};
practice.addEventListener("keydown",e=>{
  if(e.key==="?"||((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==="k")){
    e.preventDefault();e.stopPropagation();$("shortcuts").click();return;
  }
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  const key=e.key===" "?"Space":e.key;
  const cmd=practiceActions().find(c=>c[0].toLowerCase()===key.toLowerCase());
  if(cmd){e.preventDefault();if(!e.repeat)cmd[2]()}
});
window.addEventListener("resize",()=>{if(practice.open)plotPractice()});
window.addEventListener("pagehide",()=>{if(practice.open)closePractice()});
