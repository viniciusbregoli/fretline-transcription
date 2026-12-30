function melody(samples,notes){
  const fft=fourier(1024),frame=new Float64Array(640),power=new Float64Array(1024);
  const energy=new Float64Array(641),strength=new Float64Array(215);
  const pitch=new Float64Array(Math.ceil(samples.length/160)).fill(NaN);
  let index=-1;
  for(let t=0;t<pitch.length;t++){
    while(index+1<notes.length&&notes[index+1].t<=t/100)index++;
    const hint=notes[index]?.midi??Infinity;
    const start=t*160-320;
    let mean=0;
    for(let i=0;i<640;i++)mean+=(frame[i]=samples[start+i]??0);
    for(let i=0;i<640;i++){
      frame[i]-=mean/640;
      energy[i+1]=energy[i]+frame[i]*frame[i];
    }
    if(energy[640]<640e-9)continue;
    fft.forward(frame);
    for(let i=0;i<1024;i++)power[i]=fft.real[i]**2+fft.imag[i]**2;
    // Autocorrelation is real and symmetric, so the forward transform also inverts it.
    fft.forward(power);
    for(let lag=10;lag<=214;lag++){
      const norm=energy[640-lag]+energy[640]-energy[lag];
      strength[lag]=2*fft.real[lag]/(1024*Math.max(1e-12,norm));
    }
    let best=0;
    const peaks=[];
    for(let lag=11;lag<=213;lag++){
      const l=strength[lag-1],m=strength[lag],r=strength[lag+1];
      if(m<=l||m<r)continue;
      const shift=.5*(r-l)/(2*m-l-r),height=m+.25*shift*(r-l);
      if(height<.5)continue;
      const midi=69+12*Math.log2(sampleRate/(lag+shift)/440);
      const score=height+.2*Math.max(0,1-Math.abs(midi-hint)/5);
      best=Math.max(best,score);
      peaks.push({midi,score});
    }
    const top=peaks.find(p=>p.score>=.8*best);
    if(top)pitch[t]=top.midi;
  }
  return pitch;
}

function continuous(samples,frame,midi){
  const width=512,origin=frame*160-width;
  if(origin<0||origin+2*width>samples.length)return false;
  let before=0,after=0;
  for(let i=0;i<width;i++){
    before+=samples[origin+i]**2;
    after+=samples[origin+width+i]**2;
  }
  if(after>=1.1*before)return false;
  const period=sampleRate/(440*2**((midi-69)/12));
  for(let lag=Math.round(period*2**(-2/12));lag<=Math.round(period*2**(2/12));lag++){
    let cross=0,total=0;
    for(let i=origin+256;i<origin+768;i++){
      const a=samples[i],b=samples[i+lag];
      total+=a*a+b*b;
      cross+=a*b;
    }
    if(total>0&&2*cross>.9*total)return true;
  }
  return false;
}

function quantile(values,q){
  const sorted=Array.from(values).sort((a,b)=>a-b);
  const location=q*(sorted.length-1),i=Math.floor(location);
  return sorted[i]+(location-i)*(sorted[Math.ceil(location)]-sorted[i]);
}

function followBends(samples,notes,pitch){
  const kept=[];
  let i=0;
  while(i<notes.length){
    const n=notes[i++],start=Math.round(n.t*100),end=Math.round(n.end*100);
    const overlap=kept.length&&kept.at(-1).end>n.t+.02;
    kept.push(n);
    if(overlap||end-start<5||end+12>pitch.length||notes[i]?.t<n.t+.08)continue;
    const early=pitch.slice(start+1,start+4);
    if(!early.every(Number.isFinite))continue;
    const anchor=Math.round(quantile(early,.5));
    if(anchor<n.midi-1||anchor>n.midi||n.fret<n.midi-anchor)continue;
    const first=start+2;
    let last=first+1,next=i;
    while(last<pitch.length&&Math.abs(pitch[last]-pitch[last-1])<=.3&&Math.abs(pitch[last]-anchor)<3.7){
      if(next<notes.length&&Math.round(notes[next].t*100)<=last){
        const other=notes[next];
        if(notes[next+1]?.t-other.t<.06||other.midi<=anchor||other.midi-anchor>3||
            !pitch.subarray(last,last+4).some(m=>Math.abs(m-other.midi)<=1)||!continuous(samples,last,other.midi))break;
        next++;
      }
      last++;
    }
    if(last-end<12||last-first<20||(next>i&&notes[next-1].t>(last-6)*.01))continue;
    let rise=0,speed=0,glide=0;
    for(let f=end;f<end+12;f++)rise+=pitch[f]-anchor;
    for(let f=first;f<last;f++){
      if(f>=first+5)speed=Math.max(speed,Math.abs(pitch[f]-pitch[f-5]));
      if(pitch[f]-anchor>.15&&pitch[f]-anchor<.9)glide++;
    }
    if(rise/12<.4||speed>1.1||glide<5||quantile(pitch.subarray(first,last),.9)-anchor<.7)continue;
    n.fret+=anchor-n.midi;
    n.midi=anchor;
    n.end=Math.min(last/100,samples.length/sampleRate);
    i=next;
  }
  return kept;
}

function detuning(mag,midi){
  const fundamental=440*2**((midi-69)/12)*4096/sampleRate;
  const partials=[];
  let total=0;
  for(let k=1;k<=6;k++){
    const f=fundamental*k,radius=f*(2**(.6/12)-1)+1.5;
    let peak=1,amp=-1;
    for(let i=-6;i<=6;i++){
      const j=limit(Math.round(f+radius*i/6),1,2047);
      if(mag[j]>amp){peak=j;amp=mag[j]}
    }
    const coarse=peak;
    for(let j=Math.max(1,coarse-3);j<=Math.min(2047,coarse+3);j++){
      if(mag[j]>amp){peak=j;amp=mag[j]}
    }
    const left=mag[peak-1],right=mag[peak+1];
    if(amp<=left||amp<right)continue;
    const shift=limit((right-left)/Math.max(2*(2*amp-left-right),1e-8),-.5,.5);
    const delta=12*Math.log2((peak+shift)/f);
    if(Math.abs(delta)>.6)continue;
    partials.push({delta,weight:amp*f});
    total+=amp*f;
  }
  if(!partials.length)return NaN;
  partials.sort((a,b)=>a.delta-b.delta);
  let median=0,cumulative=0;
  for(const p of partials){
    cumulative+=p.weight;
    if(cumulative>=total/2){median=p.delta;break}
  }
  let value=0,mass=0;
  for(const p of partials){
    const weight=p.weight*Math.exp(-.5*((p.delta-median)/.12)**2);
    value+=weight*p.delta;
    mass+=weight;
  }
  return mass>1e-6?midi+value/mass:NaN;
}

function measureMotion(note){
  note.bend=0;note.vibrato=0;
  function segment(points){
    const n=points.length;
    if(n<16)return;
    const start=quantile(points.slice(0,4),.5),rise=quantile(points,.9)-start;
    if(Math.abs(start)<60&&rise>=75&&rise<=350)note.bend=Math.max(note.bend,Math.round(rise));
    if(n<35)return;
    let sum=0,slope=0,variance=0;
    for(let i=0;i<n;i++){
      const t=i-(n-1)/2;
      sum+=points[i];
      slope+=t*points[i];
      variance+=t*t;
    }
    const centered=points.map((p,i)=>(p-sum/n-slope/variance*(i-(n-1)/2))*(.5-.5*Math.cos(2*Math.PI*i/(n-1))));
    let bins=512;
    while(bins<n)bins*=2;
    const spec=fourier(bins).magnitude(centered);
    let best=Math.ceil(3*bins/100);
    for(let i=best+1;i<spec.length;i++)if(spec[i]>spec[best])best=i;
    const hz=best*100/bins;
    if(hz>=4&&hz<=9&&hz*n>=200&&spec[best]*4/n>12)note.vibrato=Math.round(10*hz)/10;
  }
  let points=[];
  for(const m of note.curve.slice(2,-1)){
    const value=100*(m-note.midi);
    if(m==null||Math.abs(value-points.at(-1))>55){segment(points);points=[]}
    if(m!=null)points.push(value);
  }
  segment(points);
}

function track(samples,events,lead=false,tuning=null,pairs=false){
  const dominant=melody(samples,events),initial=followBends(samples,events,dominant);
  if(lead)return trackLead(samples,initial,dominant,tuning);
  const notes=pairs?followPairs(samples,initial):initial;
  const window=new Float32Array(1280),fft=fourier(4096),taper=hann(1280);
  let next=0,active=[];
  for(let t=0;t<dominant.length;t++){
    while(next<notes.length&&Math.round(notes[next].t*100)<=t){
      const n=notes[next++];
      n.curve=[];
      active.push(n);
    }
    active=active.filter(n=>Math.round(n.end*100)>t);
    if(!active.length)continue;
    const start=t*160-640;
    for(let i=0;i<1280;i++)window[i]=(samples[start+i]??0)*taper[i];
    const mag=fft.magnitude(window);
    for(const n of active){
      let value=detuning(mag,n.midi);
      const distance=Math.abs(dominant[t]-n.midi);
      if(active.length===1&&distance<=4&&(distance>.5||!Number.isFinite(value)))value=dominant[t];
      if(n.guide)value=n.guide.values[t-n.guide.start]??value;
      n.curve.push(Number.isFinite(value)?Math.round(value*1000)/1000:null);
    }
  }
  const cycles=pairs?fourier(512):null;
  for(const note of notes){
    measureMotion(note);
    if(note.guide){
      const local={midi:note.midi,curve:Array.from(note.guide.values)};
      leadExpression(local,new Float32Array(local.curve.length).fill(1),0,cycles);
      note.vibrato=local.vibrato;
      note.depth=local.depth;
      note.paired=true;
      delete note.guide;
    }
  }
  return notes;
}
