// Keep the peak search and string comparison in step with inharmonicity.py.
function partialPairs(mono){
  const size=2048,bins=2*size,window=new Float64Array(size);
  const taper=hann(size),fft=fourier(bins);
  function sample(frame,midi){
    for(let i=0;i<size;i++)window[i]=(mono[frame*hop+i]??0)*taper[i];
    const spectrum=fft.magnitude(window);
    spectrum[bins/2]=0;
    const base=440*2**((midi-69)/12)*bins/sampleRate;
    const peaks=[];
    for(let k=1;k<=16;k++){
      const center=base*k;
      if(center>=bins/2)break;
      const radius=center*Math.min(.045,.38/k);
      let peak=0,best=-1;
      function check(x){
        const j=limit(Math.round(x),1,bins/2-1);
        if(spectrum[j]>best){best=spectrum[j];peak=j}
      }
      for(let i=-12;i<=12;i++)check(center+radius*i/12);
      const coarse=peak;
      best=-1;
      for(let i=-6;i<=6;i++)check(coarse+i);
      const log=j=>Math.log(Math.max(spectrum[j],1e-12));
      const a=log(peak-1),b=log(peak),c=log(peak+1);
      if(b<=a||b<c)continue;
      const curve=2*b-a-c;
      const shift=limit(.5*(c-a)/Math.max(1e-8,curve),-.5,.5);
      const cents=1200*Math.log2((peak+shift)/center);
      if(Math.abs(cents)>=90)continue;
      const amplitude=Math.exp(b+.25*(c-a)*shift);
      let near=0;
      for(const j of [-8,-6,-4,4,6,8])near=Math.max(near,spectrum[limit(peak+j,0,bins/2)]);
      const isolation=amplitude/Math.max(Math.hypot(amplitude,near),1e-12);
      const shape=1/Math.hypot(1,(4*curve-1.35)/.45);
      peaks.push({k,cents,strength:Math.sqrt(amplitude)*isolation*shape*k});
    }

    const ratio=2**((midi-64)/6),pairs=[];
    let total=0;
    for(let i=0;i<peaks.length;i++){
      for(let j=i+1;j<peaks.length;j++){
        const low=peaks[i],high=peaks[j];
        const delta=high.cents-low.cents;
        const scale=(high.k**2-low.k**2)*ratio;
        const weight=low.strength*high.strength*Math.min(scale/50,1);
        const tolerance=(1+2/low.k**1.15)/Math.sqrt(Math.min(1,ratio));
        pairs.push({delta,scale,weight,tolerance});
        total+=weight;
      }
    }
    for(const pair of pairs)pair.weight/=Math.max(total,1e-12);
    return pairs;
  }
  return sample;
}

function agreement(pairs,slope){
  let vote=0;
  for(const {delta,scale,weight,tolerance} of pairs){
    const expected=scale*slope;
    const error=(delta-expected)/(tolerance+.07*Math.abs(expected));
    vote+=weight/(1+error*error);
  }
  return vote;
}

function calibrate(mono,tuning){
  const pitch=melody(mono,[]),sample=partialPairs(mono);
  const estimates=tuning.map(()=>({direct:[],all:[]}));
  for(let t=0;t+12<pitch.length;t+=2){
    const segment=pitch.subarray(t+2,t+11);
    const s=tuning.findIndex(open=>segment.every(m=>Math.min(Math.abs(m-open),Math.abs(m-open-12))<.45));
    if(s<0)continue;
    const pairs=sample(t/2,tuning[s]);
    pairs.sort((a,b)=>a.delta/a.scale-b.delta/b.scale);
    let sum=0;
    const middle=pairs.find(pair=>(sum+=pair.weight)>=.5);
    if(!middle)continue;
    const slope=middle.delta/middle.scale;
    if(slope>0&&agreement(pairs,slope)>=.35){
      estimates[s].all.push(slope);
      if(segment.every(m=>Math.abs(m-tuning[s])<.45))estimates[s].direct.push(slope);
    }
  }
  return estimates.map(({direct,all},s)=>{
    const values=direct.length>=3?direct:all;
    const stretch=quantile(values,.5);
    if(values.length<3||!(stretch>0&&stretch<100)){
      throw new Error("Could not measure string "+(s+1)+". Play it alone and let it ring.");
    }
    return stretch;
  });
}

function applyProfile(mono,events,profile){
  const sample=partialPairs(mono);
  for(const event of events){
    const pairs=sample(event.frame,event.midi);
    const scores=profile.map(slope=>Math.exp(12*agreement(pairs,slope)));
    const sum=scores.reduce((a,b)=>a+b,0);
    for(let i=0;i<6;i++)event.strings[i]=.5*event.strings[i]+3*scores[i]/sum;
  }
}

function matchProfiles(mono,events,templates,tuning){
  const sample=partialPairs(mono);
  // As in timbre.combine, compare one shared instrument to the best fit per pick.
  const grids=[],evidence=[],families=[];
  for(const template of templates){
    for(let shift=-3;shift<=3;shift++){
      grids.push(template.map(c=>c*2**(shift/6)));
      evidence.push(-.25*shift*shift);
    }
    families.push(-Infinity);
  }
  let independent=0;
  const measurements=events.map(event=>{
    const pairs=sample(event.frame,event.midi);
    const legal=tuning.map(open=>event.midi>=open&&event.midi<=open+22);
    let best=0;
    const votes=new Float64Array(6*grids.length);
    for(let g=0;g<grids.length;g++){
      let local=0;
      for(let s=0;s<6;s++){
        const value=agreement(pairs,grids[g][s]);
        votes[g*6+s]=value;
        if(legal[s]&&value>local)local=value;
      }
      evidence[g]+=local;
      if(local>best)best=local;
    }
    independent+=best;
    return votes;
  });
  for(let g=0;g<evidence.length;g++){
    const i=Math.floor(g/7);
    families[i]=Math.max(families[i],evidence[g]);
  }
  families.sort((a,b)=>b-a);
  const confidence=Math.min(1,(families[0]-families[1])/Math.max(1,independent-families[0]));
  const weight=evidence.map(v=>Math.exp(2*(v-families[0])));
  const total=weight.reduce((a,b)=>a+b,0);
  return {measurements,grids,weight,total,confidence};
}

function automaticStrings(mono,events,templates,tuning){
  if(!events.length)return;
  const {measurements,grids,weight,total,confidence}=matchProfiles(mono,events,templates,tuning);
  for(let i=0;i<events.length;i++){
    const shared=new Float64Array(6),local=new Float64Array(6);
    for(let g=0;g<grids.length;g++){
      for(let s=0;s<6;s++){
        const value=measurements[i][g*6+s];
        shared[s]+=value*weight[g]/total;
        local[s]=Math.max(local[s],value);
      }
    }
    const a=shared.map(v=>Math.exp(12*v)),b=local.map(v=>Math.exp(12*v));
    const sumA=a.reduce((a,b)=>a+b,0),sumB=b.reduce((a,b)=>a+b,0);
    for(let s=0;s<6;s++){
      const p=confidence*a[s]/sumA+(1-confidence)*b[s]/sumB;
      events[i].strings[s]=.5*events[i].strings[s]+3*p;
    }
  }
}

function movingVotes(mono,note,window,sample,grids){
  const v=note.curve,first=v.findIndex(p=>p!=null);
  if(first<0||v.length-first<16)return null;
  const start=Math.round(note.t*100)*160;
  const length=Math.min(mono.length-start,v.length*160,32*160+Math.ceil(window.length*2**(4/12)));
  if(length<16*160)return null;
  const phase=new Float64Array(length),motion=new Float64Array(length);
  for(let i=0;i<length;i++){
    const j=Math.max(first,Math.floor(i/160));
    motion[i]=v[j]-note.midi+((v[j+1]??v[j])-v[j])*Math.max(0,i/160-j);
    phase[i]=(phase[i-1]??0)+2**(motion[i]/12);
  }
  const scores=grids.map(()=>new Float64Array(6));
  let count=0;
  for(let offset=0;offset<=32*160&&offset+12*160<=length;offset+=4*160){
    let k=offset;
    for(let j=0;j<window.length;j++){
      const at=phase[offset]+j;
      while(k+1<length&&phase[k+1]<at)k++;
      if(k+1>=length){window[j]=0;continue}
      const t=(at-phase[k])/(phase[k+1]-phase[k]);
      window[j]=mono[start+k]+t*(mono[start+k+1]-mono[start+k]);
    }
    const tension=2**(-motion[offset+window.length/2]/6);
    const pairs=sample(0,note.midi);
    for(let g=0;g<grids.length;g++){
      for(let s=0;s<6;s++)scores[g][s]+=agreement(pairs,tension*grids[g][s]);
    }
    count++;
  }
  return scores.map(row=>row.map(value=>value/count));
}

function checkLeadStrings(mono,notes,tuning,model){
  if(!model?.profile&&!model?.stringProfiles)return;
  const moving=notes.filter(n=>!n.slide&&(n.bend||n.prebend||(model.profile&&n.vibrato)));
  if(!moving.length)return;
  let grids=[model.profile],weights=[1],stride=1;
  if(!model.profile){
    const events=notes.map(n=>({frame:Math.floor(Math.round(n.t*100)/2),midi:n.midi}));
    const matched=matchProfiles(mono,events,model.stringProfiles,tuning);
    grids=matched.grids;
    stride=grids.length/model.stringProfiles.length;
    weights=model.stringProfiles.map((_,i)=>
      matched.weight.slice(i*stride,(i+1)*stride).reduce((a,b)=>a+b,0)/matched.total);
  }
  const window=new Float64Array(2048),sample=partialPairs(window);
  for(const note of moving){
    const scores=movingVotes(mono,note,window,sample,grids);
    if(!scores)continue;
    const votes=array(6,s=>weights.reduce((sum,w,j)=>{
      let best=0;
      for(let g=j*stride;g<(j+1)*stride;g++)best=Math.max(best,scores[g][s]);
      return sum+w*best;
    },0));
    const current=note.string-1;
    const legal=array(6,i=>i).filter(s=>note.midi>tuning[s]&&note.midi-tuning[s]<=22);
    const cutoff=Math.max(...legal.map(s=>votes[s]))-.04;
    const distance=s=>Math.abs(tuning[s]-tuning[current]);
    const best=legal.filter(s=>votes[s]>=cutoff).sort((a,b)=>distance(a)-distance(b))[0];
    if(best!=null&&votes[best]>votes[current]+.15)note.string=best+1;
  }
}
