// See double_stops.py. Group only the string search, never the actual pick times.
function pairFrames(events,logits,row){
  for(let i=1;i<events.length;i++){
    const a=events[i-1],b=events[i],gap=b.frame-a.frame;
    if(gap<2||gap>12||a.midi===b.midi||a.withPrevious||a.frame<=events[i-2]?.frame+1)continue;
    if(events[i+1]?.frame-b.frame<6||Math.max(a.midi,b.midi)<45||b.frame+8>logits.length/row)continue;
    let quiet=false;
    b.withPrevious=true;
    for(let t=a.frame+2;t<=b.frame+8&&t*row<logits.length;t++){
      const low=sigmoid(logits[t*row+a.bin+1])<.8;
      if(low&&quiet){b.withPrevious=false;break}
      quiet=low;
    }
  }
}

function followPairs(samples,notes){
  const {spectrum,independent,ridge,refine}=bendPath;
  const frames=seconds=>Math.round(seconds*100);
  const startOf=n=>frames(n.t),endOf=n=>frames(n.end);
  const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
  const weights=array(9,i=>Math.exp(-.5*(i-4)**2)),sum=mean(weights)*weights.length;
  const removed=new Set();

  function riseTime(mag,path,strength,fixed,n,held){
    const d=path.map(p=>p-n.midi),base=quantile(d.subarray(2,7),.5);
    const high=strength.map((_,t)=>t).filter(t=>d[t]>Math.max(.7,base+.62));
    const rise=high[0];
    if(high.length<10||rise<4||Math.abs(base)>.4||rise>frames(n.end-n.t)+10||rise>frames(held.end-n.t)+7)return;
    const top=quantile(d,.9);
    if(top-base<.73)return;
    let middle=0,passing=0,overlap=0,both=0,crossing=false,near=false;
    for(let t=0;t<rise+12&&t<d.length;t++){
      if(t<=rise&&Math.abs(d[t+5]-d[t])>1)return;
      const progress=(d[t]-base)/(top-base);
      if(progress>.3&&progress<.82)middle++;
      if(t>=rise+5)continue;
      const together=independent(mag[t],path[t],held.midi)>.07&&independent(mag[t],held.midi,path[t])>.075;
      if(together){overlap++;if(t<rise+4)both++}
      if(t>=rise)continue;
      if(Math.abs(d[t]-.5)<=.15)near=true;
      if(d[t]>base+.14&&d[t]<base+.63){passing++;if(together)crossing=true}
    }
    if(middle<2||passing<2||!near||overlap<4||!crossing||both<(rise+4)*.25)return;
    if(mean(high.map(i=>strength[i]-fixed[i]))<.023||quantile(high.map(i=>strength[i]),.5)<.055)return;
    return rise;
  }

  function crossing(path,peak,t,midi,rise,original){
    const delta=(a,b)=>path.subarray(t+a,t+b).map(p=>Math.abs(p-midi));
    const gain=Math.max(...peak.subarray(t,t+4))/Math.max(1e-8,...peak.subarray(t-4,t));
    if(t>=rise-10&&gain<1.22&&Math.abs(path[t-8]-midi)>.5&&Math.min(...delta(0,10))<.35&&
       Math.min(...delta(-5,5))<.5&&Math.max(...delta(-12,4))<1.4)return true;
    return midi>original&&t>=rise-3&&gain<1.45&&Math.min(...delta(0,5))<.8&&
      Math.max(...delta(-5,3))<.8&&Math.min(...delta(-14,-3))<.65;
  }

  function trace(i,held){
    const n=notes[i],start=startOf(n),nearby=[];
    let stop=Math.min(Math.round(samples.length/160),start+450);
    for(let j=i+1;j<notes.length;j++){
      const event=notes[j],at=startOf(event);
      if(event.t<=n.t+.06)continue;
      if(at>=stop)break;
      const chord=notes[j+1]?.t<=event.t+.06;
      if(chord||event.midi<n.midi||event.midi>n.midi+3||at<start+20){stop=at;break}
      nearby.push(event);
    }
    if(stop-start<50||stop<endOf(n)-6)return;
    const {mag,peak}=spectrum(samples,start,stop);
    const floor=Math.max(1e-8,.015*Math.max(...peak.subarray(2,15)));
    const quiet=peak.findIndex((v,t)=>t>=15&&v<floor);
    if(quiet>=0)mag.length=quiet;
    if(mag.length<50)return;
    let {path,strength,fixed}=ridge(mag,n.midi,held.midi);
    const rise=riseTime(mag,path,strength,fixed,n,held);
    if(rise==null)return;
    const skipped=[];
    for(const event of nearby){
      const t=startOf(event)-start;
      if(t>=path.length)break;
      if(!crossing(path,peak,t,event.midi,rise,n.midi)){path=path.slice(0,t);break}
      skipped.push(event);
    }
    if(path.length<Math.max(44,rise+10,endOf(n)-start-2))return;
    const smooth=path.map((_,k)=>{
      let v=0;
      for(let j=-4;j<=4;j++){
        const i=k+j;
        v+=weights[j+4]*path[i<0?-i-1:i>=path.length?2*path.length-i-1:i];
      }
      return v/sum;
    });
    const clip=samples.subarray(start*160,(start+path.length)*160);
    const values=refine(clip,smooth,held.midi).map(m=>limit(m,n.midi-.7,n.midi+3.9));
    n.guide={start,values};
    n.end=Math.min(samples.length/sampleRate,(start+values.length)/100);
    for(const event of skipped){
      removed.add(event);
      if(event.string===held.string&&event.midi===held.midi&&event.t===held.end)held.end=Math.min(event.end,n.end);
    }
    const a=Math.max(start,startOf(held)),b=Math.min(start+values.length,endOf(held));
    if(b-a>=15){
      const center=new Float64Array(b-a).fill(held.midi);
      held.guide={start:a,values:refine(samples.subarray(a*160,b*160),center,values.subarray(a-start,b-start),608)};
    }
  }

  const ends=notes.map(n=>n.end);
  let near=[],upcoming=0;
  for(let i=0;i<notes.length;i++){
    const n=notes[i];
    if(n.guide||removed.has(n)||n.end-n.t<.08-1e-9)continue;
    while(upcoming<notes.length&&notes[upcoming].t<n.t+.14)near.push(upcoming++);
    near=near.filter(j=>ends[j]>n.t+.045);
    if(near.length!==2)continue;
    const held=notes[near[0]===i?near[1]:near[0]];
    if(held.guide||removed.has(held)||held.t>n.t+.06||held.string===n.string||Math.abs(held.midi-n.midi)<2)continue;
    trace(i,held);
  }

  const kept=notes.filter(n=>!removed.has(n));
  let previousEnd=0;
  for(let i=1;i<kept.length;i++){
    const a=kept[i-1],b=kept[i],start=startOf(b);
    const stop=Math.min(endOf(a),endOf(b),start+450,i+1<kept.length?startOf(kept[i+1]):Infinity);
    if(i>1)previousEnd=Math.max(previousEnd,endOf(kept[i-2]));
    if(a.guide||b.guide||a.string===b.string||Math.abs(a.midi-b.midi)<2||
       stop-start<45||start-startOf(a)>24||previousEnd>start+4)continue;
    const {mag}=spectrum(samples,start,stop);
    const audible=mag.filter(row=>independent(row,a.midi,b.midi)>.07&&independent(row,b.midi,a.midi)>.07);
    if(audible.length<.4*mag.length)continue;
    const clip=samples.subarray(start*160,stop*160);
    for(const [n,other] of [[a,b],[b,a]]){
      const values=refine(clip,new Float64Array(stop-start).fill(n.midi),other.midi,608);
      if(quantile(values.map(p=>Math.abs(p-n.midi)),.95)<.5)n.guide={start,values};
    }
  }
  return kept;
}
