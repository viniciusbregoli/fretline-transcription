const sheet=$("sheet"),grids=new WeakMap();
let reading=null,beatAudio=null;

function sheetGrid(){
  if(grids.has(notes))return grids.get(notes);
  const both=song.partner&&!song.versions;
  const list=both?[...notes,...song.partner.notes].sort((a,b)=>a.t-b.t):notes;
  const automatic=estimatePulse(list);
  const entry={automatic,initial:song.grid,grid:song.grid??automatic};
  grids.set(notes,entry);
  if(song.partner)grids.set(song.partner.notes,entry);
  return entry;
}

function gridEdited(list){
  const state=grids.get(list);
  return Boolean(state&&state.initial!==(state.grid===state.automatic?undefined:state.grid));
}

function openSheet(){
  if(!independent||sheet.open)return;
  stopAudition();
  if(editing)setEditing(false);
  const focus=document.activeElement===document.body?$("sheetOpen"):document.activeElement;
  reading={focus,taps:[],clicks:new Set(),lastBeat:null};
  $("gridControls").hidden=true;
  $("sheetGrid").setAttribute("aria-expanded","false");
  $("sheetClick").setAttribute("aria-pressed","false");
  sheet.showModal();
  loadSheet();
  $("sheetPlay").focus({preventScroll:true});
}

function closeSheet(){
  const {focus}=reading;
  stopBeats();
  reading=null;
  sheet.close();
  draw();
  (focus?.isConnected&&!focus.closest("[hidden]")?focus:$("sheetOpen")).focus({preventScroll:true});
}

function loadSheet(){
  const r=reading;
  stopBeats();
  const entry=sheetGrid(),grid=entry.grid;
  const first=Math.min(notes[0].t,song.partner?.notes[0].t??duration);
  r.score=scoreBars(notes,duration,grid,first);
  r.current=-1;r.selected=null;r.looper=null;r.loopKey=null;
  $("sheetTitle").textContent=song.title;
  $("sheetLabel").textContent="Tablature"+(song.part?" / "+song.part:"");
  $("sheetPart").hidden=!song.partner;
  $("sheetDuet").hidden=!song.partner||Boolean(song.versions);
  $("sheetPart").firstElementChild.textContent=song.partner?.part??"";
  $("sheetBpm").value=grid.bpm;
  $("sheetMeter").textContent=grid.beats+"/4";
  $("sheetGrid").firstElementChild.textContent=(grid.free?"Free":grid.bpm+" BPM")+" · "+grid.beats+"/4";
  $("sheetHalf").disabled=grid.bpm<60;
  $("sheetDouble").disabled=grid.bpm>150;
  $("sheetReset").disabled=entry.grid===entry.automatic;
  $("sheetTiming").textContent=(grid.free?"Free timing. Tap the pulse or enter a tempo.":
    grid===entry.automatic?"Estimated from the picks. Adjust if the count drifts.":"Custom beat grid.")+
    " Beat one at "+grid.anchor.toFixed(2)+" s. The recording keeps its timing.";
  for(const [,,fn,id] of sheetActions())if(id)$(id).onclick=fn;
  layoutSheet();
}

function layoutSheet(){
  if(!sheet.open)return;
  const r=reading;
  const focused=document.activeElement.dataset.bar;
  r.staff=drawBars(r.score,$("sheetBars"),$("sheetBars").clientWidth);
  r.current=-1;r.selected=null;r.loopKey=null;
  showMeasure();
  if(focused!=null)(r.staff[focused]??r.staff[r.current]).button.focus({preventScroll:true});
  else if(document.activeElement===document.body)$("sheetPlay").focus({preventScroll:true});
}

function measuredBar(t){
  const rows=reading.score.bars;
  let lo=0,hi=rows.length;
  while(lo<hi){
    const mid=(lo+hi)>>1;
    if(rows[mid].time<=t)lo=mid+1;
    else hi=mid;
  }
  return Math.max(0,lo-1);
}

function showMeasure(){
  const r=reading,{score,staff}=r,t=audio.currentTime;
  const i=measuredBar(t),bar=score.bars[i],view=staff[i];
  if(i!==r.current){
    staff[r.current]?.button.classList.remove("is-current");
    r.current=i;
    r.selected=null;
    view.button.classList.add("is-current");
    $("barCount").textContent=(bar.number||"P")+" / "+(score.bars.at(-1).number||1);
    $("sheetPrev").disabled=i===0;
    $("sheetNext").disabled=i===staff.length-1;
    if(document.activeElement===document.body)$("sheetPlay").focus({preventScroll:true});
    const box=view.button.getBoundingClientRect(),paper=$("sheetPaper");
    const edge=paper.getBoundingClientRect();
    if(box.top<edge.top||box.bottom>edge.bottom)paper.scrollTop+=box.top-edge.top-6;
  }
  const tick=(t-score.start-i*score.span)*score.steps/score.beat;
  view.mark.setAttribute("transform","translate("+view.x(tick)+" 0)");
  const active=current(t);
  if(active!==r.selected){
    r.selected=active;
    $("sheetBars").querySelectorAll(".is-active").forEach(g=>g.classList.remove("is-active"));
    const n=notes[active];
    if(n)$("sheetBars").querySelector('[data-pick="'+active+'"]')?.classList.add("is-active");
    $("sheetPosition").textContent=n?nameOf(n.midi)+" · String "+n.string+" · Fret "+fretSymbol(n):
      "Bar "+(bar.number||"pickup")+" · "+clock(bar.time);
  }
  const loopKey=looping?a+"/"+b:"";
  if(loopKey!==r.loopKey){
    r.loopKey=loopKey;
    if(!looping)r.looper=null;
    for(const row of score.bars)staff[row.i].button.classList.toggle("is-loop",looping&&row.time<b&&row.end>a);
    $("sheetLoop").setAttribute("aria-pressed",looping);
  }
  const status=[audio.paused,mode,takeSound,speed,mix].join();
  if(r.status!==status){
    r.status=status;
    $("sheetPlay").firstElementChild.textContent=audio.paused?"Play":"Pause";
    $("sheetAudio").textContent=mix==="other"?"Backing":$(mode).textContent;
    $("sheetSpeed").textContent=speed+"×";
  }
  beatTick(t);
}

function seekBar(i,extend=false){
  const r=reading,rows=r.score.bars;
  const index=clamp(i,0,rows.length-1);
  if(extend){
    r.looper??=r.current;
    r.edge=index;
    loopBars(r.looper,index);
  }else{
    r.looper=null;
    const bar=rows[index];
    if(looping){a=bar.time;b=bar.end}
    stopBeats();
    seek(bar.time);
  }
}

function loopBars(first,last){
  const rows=reading.score.bars;
  a=rows[Math.min(first,last)].time;
  b=rows[Math.max(first,last)].end;
  stopBeats();
  setLoop(true);
  seek(a);
  if(audio.paused)play();
}

function toggleBarLoop(){
  const r=reading;
  if(looping){
    r.looper=null;setLoop(false);
  }else{
    r.looper=r.edge=r.current;
    loopBars(r.current,r.current);
  }
}

function assignGrid(changes){
  const state=sheetGrid();
  if(changes){
    const grid={...state.grid,...changes,free:false};
    grid.bpm=clamp(Math.round(grid.bpm*10)/10,30,300);
    state.grid=grid;
    song.grid=grid;
    if(song.partner)song.partner.grid=grid;
  }else{
    state.grid=state.automatic;
    delete song.grid;
    if(song.partner)delete song.partner.grid;
  }
  if(looping)setLoop(false);
  loadSheet();
}

function toggleGrid(){
  const open=$("gridControls").hidden;
  $("gridControls").hidden=!open;
  $("sheetGrid").setAttribute("aria-expanded",open);
  layoutSheet();
}

function tapPulse(){
  const r=reading,now=performance.now();
  if($("gridControls").hidden)toggleGrid();
  if(now-r.taps.at(-1)>2100)r.taps=[];
  r.taps.push(now);
  if(r.taps.length>8)r.taps.shift();
  if(r.taps.length<2){
    $("sheetTiming").textContent="Tap again on the next beat.";
    return;
  }
  const gaps=r.taps.slice(1).map((time,i)=>time-r.taps[i]).sort((a,b)=>a-b);
  const gap=(gaps[Math.floor(gaps.length/2)]+gaps[Math.floor((gaps.length-1)/2)])/2;
  assignGrid({bpm:60000*(audio.paused?1:speed)/gap});
}

function stopBeats(){
  for(const source of reading.clicks){
    source.onended=null;
    source.stop();source.disconnect();
  }
  reading.clicks.clear();
  reading.lastBeat=reading.lastTime=null;
}

function clickTrack(){
  const r=reading;
  r.click=!r.click;
  $("sheetClick").setAttribute("aria-pressed",r.click);
  if(r.click){
    beatAudio??=new AudioContext();
    beatAudio.resume();
    beatTick(audio.currentTime);
  }else stopBeats();
}

function beatTick(t){
  const r=reading;
  if(!r.click)return;
  if(audio.paused||t<r.lastTime-.01||t>r.lastTime+.25)stopBeats();
  r.lastTime=t;
  if(audio.paused)return;
  const {beat,start,beats}=r.score;
  const k=Math.ceil((t-start-.025*speed)/beat),next=start+k*beat;
  if(next<0||next>=duration||r.lastBeat===k||next-t>.11*speed||looping&&next>=b)return;
  r.lastBeat=k;
  const oscillator=beatAudio.createOscillator(),gain=beatAudio.createGain();
  const accent=k%beats===0;
  oscillator.frequency.value=accent?1300:830;
  const time=beatAudio.currentTime+Math.max(0,(next-t)/speed);
  gain.gain.setValueAtTime(.0001,time);
  gain.gain.exponentialRampToValueAtTime(accent?.19:.11,time+.002);
  gain.gain.exponentialRampToValueAtTime(.0001,time+.048);
  oscillator.connect(gain);gain.connect(beatAudio.destination);
  r.clicks.add(oscillator);
  oscillator.onended=()=>{r.clicks.delete(oscillator);oscillator.disconnect();gain.disconnect()};
  oscillator.start(time);oscillator.stop(time+.05);
}

function scoreText(){
  const blob=new Blob([textScore(reading.score,song.title,song.part)],{type:"text/plain;charset=utf-8"});
  const url=URL.createObjectURL(blob);
  download("tab.txt",url);
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}

function printSheet(){
  audio.pause();
  window.print();
}

function preparePaper(){
  if(!sheet.open)return;
  const out=document.createElement("div");
  out.id="sheetPrintout";
  const title=document.createElement("h1"),byline=document.createElement("p");
  const {score}=reading;
  title.textContent=song.title;
  byline.textContent=[song.part,(score.free?"Free, guide at ":"")+score.bpm+" BPM",score.beats+"/4","Standard tuning",
    "b = bend",notes.some(n=>n.prebend)?"pb = pre-bend and release":"",
    "~ = vibrato",notes.some(n=>n.slide)?"/ \\ = slide":""].filter(Boolean).join("   /   ");
  const rows=document.createElement("div"),credit=document.createElement("p");
  rows.className="printedBars";
  drawBars(score,rows,1010,true);
  credit.textContent=[song.source,song.credit].filter(Boolean).join(" · ");
  out.append(title,byline,rows,credit);
  $("sheetPrintout")?.remove();
  document.body.append(out);
  document.body.classList.add("printSheet");
}
function finishPaper(){
  $("sheetPrintout")?.remove();
  document.body.classList.remove("printSheet");
}

function sheetActions(){
  const grid=()=>sheetGrid().grid;
  const shift=dir=>seekBar(reading.current+dir);
  const extend=dir=>seekBar((reading.looper==null?reading.current:reading.edge)+dir,true);
  const actions=[
    ["Space","Play or pause",()=>audio.paused?play():audio.pause(),"sheetPlay"],
    ["1","Hear the recording",()=>selectMode("original")],
    ["2","Hear the straight tab",()=>selectMode("tab")],
    ["3","Hear the pitch curves",()=>selectMode("curve")],
    ["","Cycle listening modes",()=>selectMode(({original:"tab",tab:"curve",curve:"original"})[mode]),"sheetAudio"],
    ["S","Change playback speed",()=>{stopBeats();changeSpeed();showMeasure()},"sheetSpeed"],
    ["B","Toggle metronome",clickTrack,"sheetClick"],
    ["[","Previous bar",()=>shift(-1),"sheetPrev"],
    ["]","Next bar",()=>shift(1),"sheetNext"],
    ["L","Loop this bar or release loop",toggleBarLoop,"sheetLoop"],
    ["Shift+[","Extend loop to previous bar",()=>extend(-1)],
    ["Shift+]","Extend loop to next bar",()=>extend(1)],
    ["J","Previous note",()=>step(-1)],["K","Next note",()=>step(1)],
    [".","Edit this note",()=>openNote(false),"sheetEdit"],
    ["+","Insert a pick at the playhead",()=>openNote(true)],
    ["G","Show tempo and meter",toggleGrid,"sheetGrid"],
    ["Y","Tap tempo",tapPulse,"sheetTap"],
    ["H","Halve tempo",()=>{if(grid().bpm>=60)assignGrid({bpm:grid().bpm/2})},"sheetHalf"],
    ["D","Double tempo",()=>{if(grid().bpm<=150)assignGrid({bpm:grid().bpm*2})},"sheetDouble"],
    ["ArrowUp","Raise tempo by one",()=>assignGrid({bpm:grid().bpm+1})],
    ["ArrowDown","Lower tempo by one",()=>assignGrid({bpm:grid().bpm-1})],
    ["M","Change beats per bar",()=>assignGrid({beats:grid().beats===5?2:grid().beats+1}),"sheetMeter"],
    ["A","Put beat one at the playhead",()=>assignGrid({anchor:audio.currentTime}),"sheetBeat"],
    ["0","Reset to estimated grid",()=>assignGrid(null),"sheetReset"],
    ["T","Save text tab",scoreText,"sheetText"],
    ["X","Export this tab to MusicXML",()=>saveMusicXML(false),"sheetXml"],
    ["Cmd+P","Print tablature or save PDF",printSheet,"sheetPrint"],
    ["Cmd+S","Save a playable copy",saveCopy],
    ["Cmd+Z","Undo a note edit",()=>moveHistory(false)],
    ["Cmd+Shift+Z","Redo a note edit",()=>moveHistory(true)],
    ["Esc","Close sheet",closeSheet,"sheetClose"]
  ];
  if(song.partner)actions.push(["R","Switch to "+song.partner.part,switchPart,"sheetPart"]);
  if(song.partner&&!song.versions)actions.push(["Shift+X","Export both guitars to MusicXML",()=>saveMusicXML(true),"sheetDuet"]);
  return actions;
}

$("sheetBpm").onchange=()=>{
  const value=$("sheetBpm").valueAsNumber;
  if(value>=30&&value<=300)assignGrid({bpm:value});
  else $("sheetBpm").value=sheetGrid().grid.bpm;
};
$("sheetBars").onclick=e=>{
  const bar=e.target.closest("[data-bar]");
  if(!bar)return;
  const pick=e.target.closest("[data-pick]");
  if(pick&&!e.shiftKey)selectNote(+pick.dataset.pick);
  else seekBar(+bar.dataset.bar,e.shiftKey);
};
$("sheetKeys").onclick=()=>$("shortcuts").click();
sheet.oncancel=e=>{e.preventDefault();closeSheet()};
sheet.onkeydown=e=>{
  if(e.key==="?"||((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==="k")){
    e.preventDefault();e.stopPropagation();$("shortcuts").click();return;
  }
  if(e.target.tagName==="INPUT"){
    if(e.key==="Enter"){e.preventDefault();$("sheetGrid").focus()}
    return;
  }
  if(e.altKey)return;
  const key=e.ctrlKey||e.metaKey?(e.shiftKey?"Cmd+Shift+":"Cmd+")+e.key:e.key===" "?"Space":e.key==="="?"+":e.key==="{"?"Shift+[":
    e.key==="}"?"Shift+]":e.shiftKey&&["[","]","x"].includes(e.key.toLowerCase())?"Shift+"+e.key:e.key;
  const action=sheetActions().find(a=>a[0].toLowerCase()===key.toLowerCase());
  if(action){
    e.preventDefault();e.stopPropagation();
    if(!e.repeat||["j","k","[","]","ArrowUp","ArrowDown"].includes(key))action[2]();
  }
};
window.addEventListener("resize",layoutSheet);
window.addEventListener("beforeprint",preparePaper);
window.addEventListener("afterprint",finishPaper);
window.addEventListener("pagehide",()=>{if(reading)stopBeats()});
