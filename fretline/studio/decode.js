const step=hop/sampleRate;
const sigmoid=x=>1/(1+Math.exp(-x));

function attacks(logits,model,duration){
  const row=model.position.length*8,frames=logits.length/row;
  const found=[];
  for(let t=0;t<frames&&t*step<duration;t++){
    for(let p=0;p<row;p+=8){
      const at=t*row+p,value=logits[at];
      // Keep the first frame on a plateau, exactly as in the offline decoder.
      if(value<0||logits[at-row]>=value||logits[at-2*row]>=value||
         logits[at+row]>value||logits[at+2*row]>value)continue;
      let sustain=0;
      for(let j=0;j<5;j++)sustain+=sigmoid(logits[Math.min(t+j,frames-1)*row+p+1]);
      const strength=sigmoid(value)*(.5+.1*sustain);
      if(strength<model.threshold)continue;
      const strings=new Float64Array(6),prob=new Float64Array(6);
      for(let j=0;j<8;j++){
        const pos=Math.min(t+j,frames-1)*row+p+2;
        let peak=-Infinity,total=0;
        for(let s=0;s<6;s++)peak=Math.max(peak,logits[pos+s]);
        for(let s=0;s<6;s++)total+=(prob[s]=Math.exp(logits[pos+s]-peak));
        for(let s=0;s<6;s++)strings[s]+=prob[s]/total/8;
      }
      found.push({frame:t,midi:lowNote+p/8,strength,strings,bin:p});
    }
  }
  return found;
}

function shapes(group,tuning){
  let possible=[[]];
  const chosen=[];
  for(const event of group.sort((a,b)=>b.strength-a.strength)){
    if(chosen.length===6)break;
    const next=[];
    for(const held of possible){
      for(let s=0;s<6;s++){
        const fret=event.midi-tuning[s];
        if(fret>=0&&fret<=22&&!held.includes(s))next.push([...held,s]);
      }
    }
    if(next.length){
      chosen.push(event);
      possible=next;
    }
  }
  return {chosen,possible};
}

function assign(events,tuning,weight=1.25,calibrated=false){
  const back=[];
  let costs=new Float64Array(19);
  let held=Array.from({length:19},()=>Array(6));
  for(let i=0;i<events.length;){
    let stop=i+1;
    while(stop<events.length&&(events[stop].frame<=events[i].frame+1||events[stop].withPrevious))stop++;
    const {chosen,possible}=shapes(events.slice(i,stop),tuning);
    const fingers=[],previous=new Uint8Array(19),next=new Float64Array(19),ringing=[];
    for(let h=0;h<19;h++){
      const hand=h+1;
      let move=Infinity;
      for(let prev=0;prev<19;prev++){
        const distance=Math.abs(h-prev);
        const cost=costs[prev]+(calibrated ? .75*Math.min(5,distance) : distance);
        if(cost<move){move=cost;previous[h]=prev}
      }
      const last=held[previous[h]].slice();
      let best=Infinity;
      for(const strings of possible){
        let sum=0;
        for(let k=0;k<chosen.length;k++){
          const n=chosen[k],s=strings[k],fret=n.midi-tuning[s];
          const stretch=Math.max(hand-fret,fret-hand-3);
          const reach=fret===0?.5:stretch<=0?0:stretch===1?1:2.5+.01*Math.abs(hand-fret);
          const prior=last[s];
          const overlap=prior?.release>n.frame+1&&prior.midi!==n.midi?prior.release-n.frame-1:0;
          sum+=reach-weight*n.strings[s]+.25*Math.min(6,overlap);
        }
        if(sum<best){best=sum;fingers[h]=strings}
      }
      for(let k=0;k<chosen.length;k++)last[fingers[h][k]]=chosen[k];
      ringing.push(last);
      next[h]=best+(calibrated ? .04 : .01)*hand+move;
    }
    back.push({chosen,fingers,previous});
    costs=next;
    held=ringing;
    i=stop;
  }
  let h=costs.indexOf(Math.min(...costs));
  for(let i=back.length-1;i>=0;i--){
    const {chosen,fingers,previous}=back[i];
    for(let k=0;k<chosen.length;k++)chosen[k].string=fingers[h][k]+1;
    h=previous[h];
  }
}

function decode(logits,model,duration,mono,pairs=false){
  const events=attacks(logits,model,duration);
  if(pairs)pairFrames(events,logits,model.position.length*8);
  if(model.profile)applyProfile(mono,events,model.profile);
  else if(model.stringProfiles)automaticStrings(mono,events,model.stringProfiles,model.openStrings);
  const row=model.position.length*8,frames=logits.length/row;
  for(const event of events){
    const {frame,bin}=event;
    event.release=frames;
    for(let j=frame+2;j+1<frames;j++){
      if(sigmoid(logits[j*row+bin+1])<.8&&sigmoid(logits[(j+1)*row+bin+1])<.8){
        event.release=j;
        break;
      }
    }
  }
  const calibrated=!!(model.profile||model.stringProfiles);
  assign(events,model.openStrings,calibrated?1:1.25,calibrated);
  const free=Array(6).fill(duration),notes=[];
  for(let i=events.length-1;i>=0;i--){
    const {string,midi,frame,release}=events[i];
    if(!string)continue;
    const end=release<frames?Math.min(free[string-1],release*step):free[string-1];
    notes.push({t:frame*step,end,midi,string,fret:midi-model.openStrings[string-1]});
    free[string-1]=frame*step;
  }
  return notes.reverse();
}
