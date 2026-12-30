function xmlChild(parent,tag,value=null,attributes={}){
  const child=parent.ownerDocument.createElement(tag);
  for(const [name,text] of Object.entries(attributes))child.setAttribute(name,text);
  if(value!=null)child.textContent=String(value).replace(/[^\t\n\r\u0020-\uD7FF\uE000-\uFFFD\u{10000}-\u{10FFFF}]/gu,"");
  parent.append(child);
  return child;
}

function xmlPitch(parent,midi,prefix=""){
  const name=names[midi%12];
  xmlChild(parent,prefix+"step",name[0]);
  if(name.endsWith("#"))xmlChild(parent,prefix+"alter",1);
  xmlChild(parent,prefix+"octave",Math.floor(midi/12)-1);
}

function xmlSetup(measure,score){
  const attributes=xmlChild(measure,"attributes");
  xmlChild(attributes,"divisions",score.steps);
  const time=xmlChild(attributes,"time");
  xmlChild(time,"beats",score.beats);
  xmlChild(time,"beat-type",4);
  const clef=xmlChild(attributes,"clef");
  xmlChild(clef,"sign","TAB");
  xmlChild(clef,"line",5);
  const details=xmlChild(attributes,"staff-details");
  xmlChild(details,"staff-lines",6);
  // Tuning lines count up from low E. Technical string numbers count down from high E.
  for(let i=1;i<=6;i++)xmlPitch(xmlChild(details,"staff-tuning",null,{line:i}),openStrings[6-i],"tuning-");
  const direction=xmlChild(measure,"direction",null,{placement:"above"});
  if(score.free)xmlChild(xmlChild(direction,"direction-type"),"words","Free time, approximate beat grid");
  const tempo=xmlChild(xmlChild(direction,"direction-type"),"metronome");
  xmlChild(tempo,"beat-unit","quarter");
  xmlChild(tempo,"per-minute",score.bpm);
  xmlChild(direction,"sound",null,{tempo:score.bpm});
}

function bendRelease(n){
  // A few flat frames at the end of an unvoiced tail are poor evidence of
  // release. Require a sustained return after the curve reaches the bend.
  const nearTop=n.curve.findIndex(m=>m!=null&&100*(m-n.midi)>=.85*n.bend);
  if(nearTop<0)return 0;
  const tail=n.curve.slice(nearTop+4,-1).slice(-8).filter(m=>m!=null).sort((a,b)=>a-b);
  if(tail.length<4)return 0;
  const cents=Math.round(100*(tail[Math.floor(tail.length/2)]-n.midi));
  const distance=n.bend-Math.max(0,cents);
  return distance>=Math.max(35,.3*n.bend)?distance:0;
}

function xmlTechnique(technical,n){
  // The arrival is part of the same pluck, so there is no second note to tie to.
  if(n.slide)xmlChild(technical,"other-technical","Slide to fret "+(n.fret+n.slide));
  if(n.prebend){
    const before=xmlChild(technical,"bend");
    xmlChild(before,"bend-alter",-n.prebend/100);
    xmlChild(before,"pre-bend");
    const down=xmlChild(technical,"bend");
    xmlChild(down,"bend-alter",-n.prebend/100);
    xmlChild(down,"release");
  }
  if(n.bend){
    xmlChild(xmlChild(technical,"bend"),"bend-alter",n.bend/100);
    const release=bendRelease(n);
    if(release){
      const down=xmlChild(technical,"bend");
      xmlChild(down,"bend-alter",-release/100);
      xmlChild(down,"release");
    }
  }
  if(n.vibrato){
    const depth=n.depth?" ±"+n.depth+" cents":"";
    xmlChild(technical,"other-technical","Vibrato "+n.vibrato+" Hz"+depth);
  }
}

function rhythmValue(offset,remaining,steps){
  // Split off-beat entries before a strong beat so a syncopation reads
  // as a tie across the beat, even when its total duration is a quarter.
  const within=offset%steps;
  const limit=within?Math.min(remaining,steps-within):remaining;
  let base=4*steps;
  for(const type of ["whole","half","quarter","eighth","16th","32nd","64th"]){
    if(base%2===0&&base*1.5<=limit)return {type,dotted:true,ticks:base*1.5};
    if(base<=limit)return {type,ticks:base};
    base/=2;
  }
}

function xmlNote(measure,e,at,value,chord){
  const node=xmlChild(measure,"note");
  if(chord)xmlChild(node,"chord");
  if(e)xmlPitch(xmlChild(node,"pitch"),e.n.midi);
  else xmlChild(node,"rest");
  xmlChild(node,"duration",value.ticks);
  const ties=[];
  if(e&&e.tick<at)ties.push("stop");
  if(e&&e.stop>at+value.ticks)ties.push("start");
  for(const type of ties)xmlChild(node,"tie",null,{type});
  xmlChild(node,"voice",1);
  xmlChild(node,"type",value.type);
  if(value.dotted)xmlChild(node,"dot");
  if(!e)return;
  xmlChild(node,"stem","none");
  const notations=xmlChild(node,"notations");
  for(const type of ties)xmlChild(notations,"tied",null,{type});
  const technical=xmlChild(notations,"technical");
  xmlChild(technical,"string",e.n.string);
  xmlChild(technical,"fret",e.n.fret);
  if(e.tick===at)xmlTechnique(technical,e.n);
}

function xmlMeasure(part,score,index,skip){
  const bar=score.bars[index];
  const number=index+(score.bars[0].number===0?0:1);
  const measure=xmlChild(part,"measure",null,number?{number}:{number,implicit:"yes"});
  if(index===0)xmlSetup(measure,score);
  const events=bar?[...bar.held,...bar.attacks]:[];
  if(!events.length&&number){
    const node=xmlChild(measure,"note");
    xmlChild(node,"rest",null,{measure:"yes"});
    xmlChild(node,"duration",score.ticks);
    return;
  }
  // Cut a chord at each pick and release, tying only strings that keep
  // ringing. This represents six independent durations in one voice.
  const downbeat=index*score.ticks,end=downbeat+score.ticks;
  const start=number?downbeat:skip*score.steps;
  const steps=new Set([end]);
  for(const e of events){
    if(e.tick>start)steps.add(e.tick);
    if(e.stop<end)steps.add(e.stop);
  }
  let at=start;
  for(const stop of Array.from(steps).sort((a,b)=>a-b)){
    const chord=events.filter(e=>e.tick<=at&&e.stop>at).sort((a,b)=>b.n.string-a.n.string);
    while(at<stop){
      const value=rhythmValue(at-downbeat,stop-at,score.steps);
      if(!chord.length)xmlNote(measure,null,at,value,false);
      else chord.forEach((e,i)=>xmlNote(measure,e,at,value,i>0));
      at+=value.ticks;
    }
  }
}

function musicXML(both=false){
  const duet=both&&song.partner&&!song.versions;
  const parts=duet?[song,song.partner].sort((a,b)=>Number(b.part==="Solo")-Number(a.part==="Solo")):[song];
  const {grid}=sheetGrid();
  const first=Math.min(notes[0].t,song.partner?.notes[0].t??duration);
  const scores=parts.map(p=>scoreBars(p.notes,p.duration,grid,first));
  const doc=document.implementation.createDocument(null,"score-partwise");
  const root=doc.documentElement;
  root.setAttribute("version","4.0");
  xmlChild(xmlChild(root,"work"),"work-title",song.title);
  const meta=xmlChild(root,"identification");
  xmlChild(xmlChild(meta,"encoding"),"software","Fretline");
  const sources=new Set(parts.flatMap(p=>[p.source,p.credit]).filter(Boolean));
  if(sources.size)xmlChild(meta,"source",Array.from(sources).join(" · "));
  const group=xmlChild(root,"part-list");
  for(const [i,p] of parts.entries()){
    const id="P"+(i+1),inst={id:id+"-I1"};
    const listing=xmlChild(group,"score-part",null,{id});
    xmlChild(listing,"part-name",p.part??"Guitar");
    const instrument=xmlChild(listing,"score-instrument",null,inst);
    xmlChild(instrument,"instrument-name","Guitar");
    xmlChild(instrument,"instrument-sound","pluck.guitar");
    const midi=xmlChild(listing,"midi-instrument",null,inst);
    xmlChild(midi,"midi-channel",i+1);
    xmlChild(midi,"midi-program",26);
  }
  const count=Math.max(...scores.map(s=>s.bars.length));
  // A pickup ends at the first full bar in both parts. Remove leading
  // silence on their common subdivision without clipping an early pick.
  const scale=Math.min(...scores.map(s=>s.steps));
  const firstBeat=Math.min(...scores.map(s=>s.events[0].tick/s.steps));
  const skip=Math.min(grid.beats-1/scale,Math.floor(firstBeat*scale)/scale,
    Math.max(0,Math.round(-scores[0].start*scale/scores[0].beat)/scale));
  for(const [i,score] of scores.entries()){
    const part=xmlChild(root,"part",null,{id:"P"+(i+1)});
    for(let k=0;k<count;k++)xmlMeasure(part,score,k,skip);
  }
  return '<?xml version="1.0" encoding="UTF-8"?>\n'+new XMLSerializer().serializeToString(doc);
}

function saveMusicXML(both){
  const blob=new Blob([musicXML(both)],{type:"application/vnd.recordare.musicxml+xml"});
  const url=URL.createObjectURL(blob);
  download(both?"duet.musicxml":"musicxml",url);
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}
