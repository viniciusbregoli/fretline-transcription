function alignedPicks(list,beat){
  const picks=[];
  for(const [index,n] of list.entries()){
    const last=picks.at(-1);
    // Keep a brushed chord together, but never fuse two picks of one string.
    if(!last||n.t-last.t>Math.min(.045,beat*.11)||last.members.some(m=>m.n.string===n.string)){
      picks.push({t:n.t,members:[]});
    }
    picks.at(-1).members.push({n,index});
  }
  return picks;
}

function scoreBars(list,duration,grid,firstPick=list[0].t){
  const {bpm,beats,anchor}=grid;
  const beat=60/bpm,span=beat*beats;
  let start=anchor-Math.floor(anchor/span)*span;
  if(start>firstPick+.02)start-=span;
  const picks=alignedPicks(list,beat);
  let steps=grid.steps??4;
  const round=t=>Math.max(0,Math.round((t-start)*steps/beat));
  // Refine the grid for a fast repeated note. Prefer a slightly displaced
  // attack to dropping a second note that quantizes to the same position.
  const events=[];
  while(true){
    const strings=Array(7).fill(null);
    events.length=0;
    let collision=false;
    for(const group of picks){
      let tick=round(group.t);
      for(const {n} of group.members){
        const previous=strings[n.string];
        if(previous&&previous.tick>=tick){collision=true;tick=previous.tick+1}
      }
      for(const {n,index} of group.members){
        const previous=strings[n.string];
        if(previous)previous.stop=Math.min(previous.stop,tick);
        const event={n,index,tick,stop:Math.max(tick+1,round(n.end))};
        events.push(event);
        strings[n.string]=event;
      }
    }
    if(!collision||steps>=16)break;
    steps*=2;
  }
  const ticks=steps*beats;
  const final=events.reduce((stop,e)=>Math.max(stop,e.stop),0);
  const size=Math.max(1,Math.ceil((duration-start)/span-1e-4),Math.ceil(final/ticks));
  const bars=Array.from({length:size},(_,i)=>({
    i,number:i+(start<-.02?0:1),time:Math.max(0,start+span*i),
    end:Math.min(duration,start+span*(i+1)),attacks:[],held:[]
  }));
  for(const e of events){
    const first=Math.floor(e.tick/ticks),last=Math.floor((e.stop-1)/ticks);
    bars[first].attacks.push(e);
    for(let i=first+1;i<=last;i++)bars[i].held.push(e);
  }
  // Include anticipated attacks on beat one in the loop for that bar.
  for(const bar of bars){
    if(bar.attacks.length)bar.time=Math.min(bar.time,bar.attacks[0].n.t);
    if(bar.i)bars[bar.i-1].end=bar.time;
  }
  return {bpm,beats,beat,start,span,steps,ticks,events,bars,free:grid.free};
}

function fretSymbol(n){
  return String(n.fret)+(n.slide?(n.slide>0?"/":"\\")+(n.fret+n.slide):"");
}

function tabSymbol(n){
  const target=n.fret+Math.round((n.prebend||n.bend)/50)/2;
  const bend=n.prebend?"pb"+target+"r"+n.fret:n.bend?"b"+target:"";
  return fretSymbol(n)+bend+(n.vibrato?"~":"");
}

function textScore(score,title,part){
  const lines=[title+(part?" / "+part:""),(score.free?"Free, guide at ":"")+score.bpm+" BPM   "+score.beats+"/4   Standard tuning",
    "b = bend toward fret   pb = pre-bend   r = release   ~ = vibrato",
    "/ = slide up   \\ = slide down   = = held note",""];
  const {ticks,steps}=score;
  for(const bar of score.bars){
    const rows=Array.from({length:7},()=>Array(ticks).fill(""));
    for(let i=0;i<ticks;i+=steps)rows[0][i]=String(1+i/steps);
    for(const {n,tick,stop} of [...bar.held,...bar.attacks]){
      const start=tick-bar.i*ticks;
      if(start>=0)rows[n.string][start]=tabSymbol(n);
      for(let i=Math.max(0,start+1);i<Math.min(ticks,stop-bar.i*ticks);i++)rows[n.string][i]="=";
    }
    const sizes=rows[0].map((_,i)=>Math.max(2,...rows.map(row=>row[i].length+1)));
    lines.push(bar.number?"Bar "+bar.number:"Pickup");
    for(const [s,row] of rows.entries()){
      const string=s?["","e","B","G","D","A","E"][s]+"|":"  ";
      lines.push(string+row.map((v,i)=>v.padEnd(sizes[i],s?"-":" ")).join("")+(s?"|":""));
    }
    lines.push("");
  }
  return lines.join("\n");
}
