function ink(parent,tag,attrs={},text){
  const element=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [name,value] of Object.entries(attrs))element.setAttribute(name,value);
  if(text!=null)element.textContent=text;
  parent.append(element);
  return element;
}

function barSpacing(score,bar,left,right){
  const offset=bar.i*score.ticks;
  const ticks=[...new Set([0,...bar.attacks.map(e=>e.tick-offset),score.ticks])].sort((a,b)=>a-b);
  const wide=bar.attacks.some(e=>e.n.slide);
  const stride=Math.min(wide?43:26,(right-left)/(ticks.length-1));
  // Keep two-digit frets distinct. Interpolate between attacks so the play
  // cursor and beat marks follow the same spacing as the printed notes.
  let last=left-stride;
  const positions=ticks.map((tick,i)=>{
    const ideal=left+(right-left)*tick/score.ticks;
    const limit=right-(ticks.length-1-i)*stride;
    last=Math.min(limit,Math.max(last+stride,ideal));
    return last;
  });
  const x=tick=>{
    let k=1;
    while(k<ticks.length-1&&ticks[k]<tick)k++;
    const f=clamp((tick-ticks[k-1])/(ticks[k]-ticks[k-1]),0,1);
    return positions[k-1]+f*(positions[k]-positions[k-1]);
  };
  return {x,stride};
}

function drawPitches(svg,events,x,start,ticks,width){
  const moving=events.filter(e=>e.n.bend||e.n.vibrato||e.n.slide||e.n.prebend);
  if(!moving.length)return;
  const featured=moving.find(e=>e.n.slide||e.n.prebend)?.n??moving.reduce((a,b)=>b.n.bend>a.n.bend?b:a).n;
  const label=featured.slide?"Slide "+fretSymbol(featured):featured.prebend?"Release "+featured.prebend+"¢":
    featured.bend?"+"+featured.bend+"¢":featured.vibrato+" Hz";
  ink(svg,"text",{x:width/2,y:11,class:"motionLabel"},label);
  for(const {n,tick,stop} of moving){
    const peak=n.curve.reduce((value,m)=>m==null?value:Math.max(value,Math.abs(m-n.midi)),.2);
    const wide=n.bend||n.slide||n.prebend;
    const base=n.slide<0?20:wide?35:29,gain=(wide?16:9)/peak;
    let path="",move=true;
    for(let j=0;j<n.curve.length;j++){
      const m=n.curve[j],at=tick-start+(stop-tick)*j/Math.max(1,n.curve.length-1);
      if(m==null||at<0||at>ticks){move=true;continue}
      const y=clamp(base-(m-n.midi)*gain,18,40);
      path+=(move?"M":"L")+x(at).toFixed(1)+" "+y.toFixed(1);
      move=false;
    }
    if(path)ink(svg,"path",{d:path,class:"motionLine"});
  }
}

function staffBar(score,bar,width,first,printing){
  const button=document.createElement(printing?"div":"button");
  button.className="staffBar";
  const start=bar.i*score.ticks;
  const left=first?40:bar.attacks.some(e=>e.n.slide)?22:16,right=width-7;
  const {x,stride}=barSpacing(score,bar,left,right);
  const y=string=>53+18*(string-1);
  const svg=ink(button,"svg",{viewBox:"0 0 "+width+" 175","aria-hidden":"true"});
  const line=(x1,y1,x2,y2,cls)=>ink(svg,"line",{x1,y1,x2,y2,class:cls});
  const text=(x,y,value,cls)=>ink(svg,"text",{x,y,class:cls},value);
  if(!printing){
    button.dataset.bar=bar.i;
    button.title="Go to "+(bar.number?"bar "+bar.number:"pickup")+". Shift-click to extend the loop.";
    button.setAttribute("aria-label",(bar.number?"Bar "+bar.number:"Pickup")+" at "+clock(bar.time)+", "+
      (bar.attacks.map(({n})=>nameOf(n.midi)+" on string "+n.string+", fret "+n.fret+
        (n.slide?", slide to "+(n.fret+n.slide):n.prebend?", pre-bend and release":"")).join(", ")||"no attacks"));
  }
  const margin=first?22:0;
  text(margin+7,11,bar.number?String(bar.number).padStart(2,"0"):"P","barNumber");
  text(width-8,11,clock(bar.time),"barTime");
  for(let s=1;s<=6;s++){
    if(first)text(9,y(s),tuning[s-1],"tune");
    line(margin,y(s),width,y(s),"stringLine");
  }
  line(margin,y(1),margin,y(6),"barRule");
  line(width,y(1),width,y(6),"barRule");
  for(let i=0;i<score.beats;i++){
    const pos=x(i*score.steps);
    line(pos,43,pos,152,"beatRule");
    text(pos,163,i+1,"beatCount");
  }
  const events=[...bar.held,...bar.attacks];
  drawPitches(svg,events,x,start,score.ticks,width);
  for(const e of events){
    const tick=e.tick-start,stop=e.stop-start,v=y(e.n.string);
    const from=tick<0?margin:x(tick),until=stop>=score.ticks?width:x(stop);
    line(from,v,until,v,"ring");
    if(tick<0)ink(svg,"path",{d:"M"+(margin+3)+" "+(v-4)+"q7 -7 14 0",class:"carry"});
  }
  const mark=printing?null:line(0,19,0,152,"scoreCursor");
  for(const e of bar.attacks){
    const n=e.n,pos=x(e.tick-start),v=y(n.string),fret=fretSymbol(n);
    const g=ink(svg,"g",{class:"fret","data-pick":e.index,transform:"translate("+pos+" "+v+")"});
    const size=Math.min(n.slide?13:15,stride/Math.max(1,.73*fret.length));
    const pad=Math.min(stride-1,n.slide?9*fret.length:fret.length>1?22:16);
    ink(g,"rect",{x:-pad/2,y:-8.5,width:pad,height:17,rx:3});
    ink(g,"text",{"font-size":size},fret);
    if(n.bend||n.vibrato||n.prebend){
      ink(g,"text",{x:pad/2-1,y:-6,class:"gesture"},n.prebend?"pb":n.bend?"b":"~");
    }
  }
  return {button,mark,x};
}

function drawBars(score,container,width,printing=false){
  const output=[];
  const fragment=document.createDocumentFragment();
  const columns=Math.max(1,Math.min(3,Math.floor(width/333)));
  let i=0;
  while(i<score.bars.length){
    const row=document.createElement("div");
    row.className="staffLine";
    let count=columns;
    // Leave room for the string labels on the first measure of a system.
    for(;count>1;count--){
      const small=score.bars.slice(i,i+count).every((bar,j)=>{
        const attacks=new Set(bar.attacks.map(e=>e.tick)).size;
        return attacks*23+(j===0?48:24)<=width/count;
      });
      if(small)break;
    }
    for(let j=0;j<count&&i<score.bars.length;j++,i++){
      const staff=staffBar(score,score.bars[i],Math.floor(width/count),j===0,printing);
      row.append(staff.button);
      staff.button.style.width=(100/count)+"%";
      output.push(staff);
    }
    fragment.append(row);
  }
  container.replaceChildren(fragment);
  return output;
}
