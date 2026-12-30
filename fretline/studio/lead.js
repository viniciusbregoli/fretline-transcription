// Keep the time grid and motion tests in sync with fretline.lead.
function cycleEnergy(samples,start,pitch){
  if(start<1||(start+pitch.length)*160>samples.length)return null;
  const sample=at=>{
    const lo=Math.floor(at);
    return samples[lo]+(at-lo)*(samples[lo+1]-samples[lo]);
  };
  const blocks=[];
  for(let frame=0;frame+1<pitch.length;frame++){
    let error=0,energy=0;
    for(let j=0;j<160;j++){
      const m=pitch[frame]+(pitch[frame+1]-pitch[frame])*j/160;
      const half=sampleRate/880*2**((69-m)/12);
      if(!(half<160))return null;
      const center=(start+frame)*160+j,a=sample(center-half),b=sample(center+half);
      error+=(a-b)**2;
      energy+=a*a+b*b;
    }
    blocks.push({error,energy});
  }
  return blocks;
}

function continuousCycles(samples,pitch,start){
  if(start<5||start+5>pitch.length)return false;
  const blocks=cycleEnergy(samples,start-4,pitch.subarray(start-4,start+5));
  return blocks&&blocks.every(({error,energy},i)=>!i||
    error+blocks[i-1].error<.02*(energy+blocks[i-1].energy));
}

function quickBend(samples,pitch,frame,note,level,first,tuning){
  const v=note.curve.slice(first);
  if(v.length<11||(!note.bend&&v.length>40))return;
  const peak=level.subarray(first,note.curve.length).reduce((a,b)=>Math.max(a,b),0);
  const strong=(_,i)=>level[first+i]>peak*.02;
  const clear=v.filter(strong);
  if(clear.length<9)return;
  const base=quantile(v.slice(0,3),.5),height=quantile(clear,.95)-base;
  if(height<.68||height>3.75)return;
  const crossing=q=>v.findIndex((p,i)=>strong(p,i)&&p>base+q*height);
  const begin=crossing(.14),top=crossing(.82);
  if(top>22)return;
  const original=note.bend;
  note.bend=0;
  if(top<5||top-begin<4||clear.filter(p=>p>base+.72*height).length<3)return;
  let speed=0;
  for(let j=Math.max(1,begin);j<=top;j++){
    const step=v[j]-v[j-1];
    if(step<-.10||step>.28*height)return;
    speed=Math.max(speed,step);
  }
  let last=true;
  for(let j=0;j<=top;j++){
    const observed=Math.abs(pitch[frame+first+j]-v[j])<.25;
    if(!last&&!observed)return;
    last=observed;
  }
  const left=Math.max(2,begin-1);
  const blocks=cycleEnergy(samples,frame+first+left,v.slice(left,top+2));
  if(!blocks)return;
  const errors=blocks.map(b=>b.error/Math.max(b.energy,1e-6));
  const [maxError,meanError]=speed>.225?[.02,.008]:[.06,.03];
  if(Math.max(...errors)>maxError||errors.reduce((a,b)=>a+b,0)>meanError*errors.length)return;
  const low=.5*Math.min(...v.slice(0,4).map((p,i)=>p+v[i+1]));
  let anchor=note.midi;
  if(anchor>40&&(!note.string||anchor>tuning[note.string-1])&&anchor-low>.45&&anchor-low<1.45)anchor--;
  if(Math.abs(base-anchor)>.62){note.bend=original;return}
  note.bend=original&&anchor===note.midi?original:Math.round(height*100);
  note.midi=anchor;
  return frame+first+top;
}

const motionTaper=array(320,i=>.5-.5*Math.cos(2*Math.PI*i/319));
function refineMotion(samples,frame,note,first,stop,threshold){
  const v=note.curve.slice(first,stop);
  for(let i=2;i<v.length-2;i++){
    if(![-2,-1,1,2].some(d=>Math.abs(v[i]-v[i+d])>threshold))continue;
    let cross=0,square=0,power=0,residual=0;
    for(let j=-160;j<160;j++){
      const k=j<0?i-1:i;
      const pitch=v[k]+(v[k+1]-v[k])*(i-k+j/160);
      const half=sampleRate/880*2**((69-pitch)/12);
      const center=(frame+first+i)*160+j,left=center-half,right=center+half;
      const l=Math.floor(left),r=Math.floor(right);
      const a=samples[l+1]-samples[l],b=samples[r+1]-samples[r];
      const x=samples[l]+a*(left-l),y=samples[r]+b*(right-r);
      const error=x-y,derivative=(a+b)*half*(Math.LN2/12),w=motionTaper[j+160];
      cross+=w*error*derivative;
      square+=w*derivative*derivative;
      power+=w*(x*x+y*y);
      residual+=w*error*error;
    }
    const change=-cross/Math.max(1e-9,square);
    if(residual<.018*power&&Math.abs(change)<.3&&Math.abs(v[i]+change-note.midi)<=4)note.curve[first+i]+=change;
  }
}

function refineBend(samples,frame,note,level,first){
  refineMotion(samples,frame,note,first,first+40,.10);
  const values=note.curve.slice(first,first+40);
  const floor=.08*level.subarray(0,note.curve.length).reduce((a,b)=>Math.max(a,b),0);
  const strong=i=>level[first+i]>floor;
  const peak=values.slice(0,-2).reduce((best,p,i)=>strong(i)&&p>(values[best]??-Infinity)?i:best,-1);
  if(peak>=0&&values.some((p,i)=>i>peak&&strong(i)&&p<values[peak]-.35)){
    const height=Math.round(100*(values[peak]-quantile(values.slice(0,3),.5)));
    if(height>=68&&height<=375&&Math.abs(height-note.bend)<35)note.bend=height;
  }
}

function pulsePairs(x,level,floor){
  const peaks=[],pairs=[];
  for(let i=1;i<x.length-1;i++)if(x[i]>x[i-1]&&x[i]>=x[i+1])peaks.push(i);
  function lowest(start,stop){
    let k=start;
    for(let i=start+1;i<stop;i++)if(x[i]<x[k])k=i;
    return k;
  }
  function spread(u,v){
    let power=0;
    for(let i=u+1;i<=v;i++)power+=(x[i]-x[i-1])**2;
    return (x[u]-x[v])**2>=.6*(v-u)*power;
  }
  for(let j=0;j<peaks.length;j++){
    const a=peaks[j];
    if(a<2||level[a]<floor)continue;
    for(let k=j+1;k<peaks.length;k++){
      const b=peaks[k],period=b-a;
      if(period>33)break;
      if(period<11)continue;
      const middle=lowest(a+1,b),left=x[a]-x[middle],right=x[b]-x[middle],swing=left+right;
      if(Math.min(left,right)<.12||Math.max(left,right)>1.3||swing<.31)continue;
      if(Math.min(middle-a,b-middle)<.3*period||level.subarray(a,b+1).some(v=>v<floor))continue;
      const margin=Math.round(.75*period),i=lowest(Math.max(0,a-margin),a);
      const stop=lowest(b+1,Math.min(x.length,b+margin+1)),side=Math.min(x[a]-x[i],x[b]-x[stop]);
      if(Math.min(a-i,stop-b)<.15*period||side<Math.max(.04,.1*swing))continue;
      if(spread(a,middle)&&spread(middle,b))pairs.push({score:side+swing,a,middle,b,margin});
    }
  }
  return pairs;
}

function shortVibrato(samples,frame,note,level,first,refine){
  const v=note.curve.slice(first);
  if(v.length<19)return;
  const energy=level.subarray(first,note.curve.length);
  const floor=.08*level.subarray(0,note.curve.length).reduce((a,b)=>Math.max(a,b),0);
  const pairs=pulsePairs(v,energy,floor).concat(pulsePairs(v.map(x=>-x),energy,floor));
  const peak=i=>i+.5*(v[i+1]-v[i-1])/(2*v[i]-v[i-1]-v[i+1]);
  pairs.sort((x,y)=>y.score-x.score||y.a-x.a||y.middle-x.middle||y.b-x.b);
  for(const {a,middle,b,margin} of pairs){
    const blocks=cycleEnergy(samples,frame+first+a,v.slice(a,b+1));
    if(!blocks||blocks.some(({error,energy})=>error>=.02*energy))continue;
    note.vibrato=Math.round(1000/(peak(b)-peak(a)))/10;
    if(refine)refineMotion(samples,frame,note,first+Math.max(0,a-margin),first+b+margin+1,.035);
    note.depth=Math.round(25*Math.abs(note.curve[first+a]+note.curve[first+b]-2*note.curve[first+middle]));
    break;
  }
}

function bendAttacks(samples,pitch,level,events,tuning,peak){
  const contrast=level.map((v,i)=>{
    const delta=.6*v+.4*(level[i+1]??0)-.875*((level[i-1]??0)+(level[i-2]??0));
    return delta>=Math.max(1e-5,.035*peak)?delta:0;
  });
  let i=0;
  for(let t=0;t<level.length;t++){
    if(!contrast[t]||contrast[t]<Math.max(...contrast.subarray(Math.max(0,t-5),t+6)))continue;
    while(i<events.length&&events[i].frame<t-4)i++;
    if((i&&events[i-1].frame>t-9)||t+11>pitch.length)continue;
    const early=pitch.slice(t+1,t+5).filter(Number.isFinite);
    if(early.length<3)continue;
    const center=quantile(early,.5),midi=Math.round(center);
    if(midi<40||midi>86||!pitch.subarray(t+5,t+23).some(v=>v>center+.55))continue;
    const energy=level.subarray(t,t+35);
    const trace=leadTrace(pitch.subarray(t,t+35),energy,{midi,string:0},tuning);
    if(!trace)continue;
    const n={midi,string:0,curve:trace.curve,bend:0};
    const top=quickBend(samples,pitch,t,n,energy,trace.first,tuning);
    if(top==null)continue;
    const current=events[i]?.frame<=t+4?events[i]:null;
    if(current&&(current.midi<n.midi||current.midi-n.midi>4))continue;
    let j=i+(current?1:0);
    while(j<events.length&&events[j].frame<=top+2){
      const target=events[j];
      if(target.midi<=n.midi||target.midi-n.midi>4||!continuousCycles(samples,pitch,target.frame))break;
      j++;
    }
    if(current&&current.midi-n.midi<=1&&j===i+1)continue;
    if(j===i&&events[j]?.frame<t+11)continue;
    const frame=current&&Math.abs(current.frame-t)<=2?current.frame:t;
    let string=j>i?events[i].string:0;
    if(string&&n.midi<tuning[string-1])string=0;
    events.splice(i,j-i,{frame,midi:n.midi,string});
  }
}

function risingBend(samples,pitch,level,prev,e,tuning){
  const stop=e.frame+6;
  if(e.midi<=prev.midi||e.midi-prev.midi>4||e.frame-prev.frame<10||stop>pitch.length)return false;
  const rise=pitch[stop-1]-pitch[e.frame-10];
  if(!(rise>.45))return false;
  let speed=0,bursts=0;
  for(let t=e.frame-9;t<stop;t++){
    const delta=pitch[t]-pitch[t-1];
    if(!(delta>-.10&&delta<.40))return false;
    bursts+=Math.max(0,delta-speed);
    speed=delta;
  }
  if(bursts>=rise/5)return false;
  if(!continuousCycles(samples,pitch,e.frame))return false;
  const measured=leadTrace(pitch.subarray(prev.frame,stop),level.subarray(prev.frame,stop),prev,tuning);
  return measured?.curve.length===stop-prev.frame;
}

function leadAttacks(samples,notes,pitch,level,tuning){
  const events=[];
  for(let i=0;i<notes.length;){
    const start=Math.round(notes[i].t*100);
    let stop=i+1;
    while(stop<notes.length&&Math.round(notes[stop].t*100)<start+4)stop++;
    const voiced=pitch.slice(start+2,start+8).filter(Number.isFinite);
    let chosen=notes[i],best=Infinity;
    if(voiced.length&&stop>i+1){
      for(let j=i;j<stop;j++){
        const distance=quantile(voiced.map(m=>Math.abs(m-notes[j].midi)),.5);
        if(distance<best){best=distance;chosen=notes[j]}
      }
    }
    events.push({frame:Math.round(chosen.t*100),midi:chosen.midi,string:chosen.string});
    i=stop;
  }
  const peak=level.reduce((a,b)=>Math.max(a,b),0);
  const rises=new Float64Array(level.length);
  for(let t=0;t<level.length;t++){
    let before=0,after=0;
    for(let k=0;k<6;k++){
      before+=level[t-8+k]??0;
      after+=level[t+k]??0;
    }
    if(after/6>=Math.max(1e-5,peak*.025))rises[t]=after-4*before;
  }
  const count=events.length;
  let next=0;
  for(let t=0;t<level.length;t++){
    if(rises[t]<=0)continue;
    while(next<count&&events[next].frame<=t-10)next++;
    if(next<count&&events[next].frame<t+10)continue;
    if(rises[t]<Math.max(...rises.subarray(Math.max(0,t-8),t+9)))continue;
    const voiced=pitch.slice(t+1,t+10).filter(Number.isFinite);
    if(voiced.length<7)continue;
    const center=quantile(voiced,.5),midi=Math.round(center);
    if(midi>=40&&midi<=86&&quantile(voiced.map(p=>Math.abs(p-center)),.8)<=.32)
      events.push({frame:t,midi,string:0});
  }
  events.sort((a,b)=>a.frame-b.frame);
  bendAttacks(samples,pitch,level,events,tuning,peak);
  const kept=[];
  for(const e of events){
    const prev=kept.at(-1);
    if(prev&&risingBend(samples,pitch,level,prev,e,tuning))continue;
    if(prev&&e.midi===prev.midi&&e.frame-prev.frame>=10){
      const window=pitch.subarray(e.frame-10,e.frame+6);
      if(Math.max(...window)-Math.min(...window)>=.25&&
         window.every((p,i)=>!i||Math.abs(p-window[i-1])<.25)&&continuous(samples,e.frame,e.midi))continue;
    }
    kept.push(e);
  }
  return kept;
}

function leadTrace(pitch,level,event,tuning){
  const {string}=event;
  let midi=event.midi,first=-1;
  const early=[];
  for(let i=0;i<Math.min(10,pitch.length);i++){
    if(Math.abs(pitch[i]-midi)<1.65){
      if(first<0)first=i;
      early.push(pitch[i]);
    }
  }
  if(early.length<2)return null;
  const initial=quantile(early.slice(0,4),.5),late=pitch.slice(6,12).filter(Number.isFinite);
  if(string&&midi>tuning[string-1]&&midi-initial>.65&&midi-initial<1.45&&
     late.length&&quantile(late,.5)>initial+.45)midi--;
  let peak=Math.max(...level.subarray(0,10)),last=first,highest=pitch[first];
  const curve=Array(first).fill(null);
  curve.push(pitch[first]);
  for(let j=first+1;j<pitch.length;j++){
    const gap=j-last;
    if(gap>6)break;
    let p=pitch[j];
    if(!Number.isFinite(p)||level[j]<peak*.004)continue;
    if(Math.abs(p-12-curve[last])<.27&&level[j]<peak*.6)p-=12;
    const returning=highest>=midi+1.3&&p>=midi-.25&&p<curve[last]&&curve[last]>=midi+.5;
    let jump=(returning?.65:.35)+.105*gap;
    if(gap===1&&j>=2&&j+1<pitch.length&&curve[last-1]!=null&&
       curve[last]-curve[last-1]>.12&&pitch[j+1]-p>.12)jump=.75;
    if(Math.abs(p-midi)>4||Math.abs(p-curve[last])>jump)continue;
    peak=Math.max(peak,level[j]);
    highest=Math.max(highest,p);
    for(let k=1;k<gap;k++)curve.push(curve[last]+(p-curve[last])*k/gap);
    curve.push(p);
    last=j;
  }
  if(last-first<(string?4:10))return null;
  const smoothed=curve.map((m,i)=>m==null?null:.25*(curve[i-1]??m)+.5*m+.25*(curve[i+1]??m));
  return {midi,curve:smoothed,first};
}

function leadCycle(window,stride,fft){
  const n=window.length,slow=stride>1;
  let sum=0,slope=0,variance=0;
  for(let i=0;i<n;i++){
    const t=i-(n-1)/2;
    sum+=window[i];
    slope+=window[i]*t;
    variance+=t*t;
  }
  const centered=window.map((m,i)=>m-sum/n-slope/variance*(i-(n-1)/2));
  const x=centered.map((p,i)=>{
    let smooth=0;
    for(let j=i-11;j<=i+11;j++)smooth+=centered[limit(j,0,n-1)]/23;
    return p-smooth;
  });
  const taper=array(n,i=>.5-.5*Math.cos(2*Math.PI*i/(n-1)));
  const spec=fft.magnitude(x.map((v,i)=>v*taper[i]));
  let peak=11;
  for(let i=12;i<spec.length;i++)if(spec[i]>spec[peak])peak=i;
  const frequency=peak*100/512;
  if(frequency<2.85||frequency>9||frequency*n<(slow?210:245))return null;
  const amplitude=4*spec[peak]/(n-1);
  const power=2*x.reduce((sum,v,i)=>sum+taper[i]*v*v,0)/(n-1);
  const coherence=amplitude**2/Math.max(1e-9,2*power);
  function correlation(lag){
    let total=0,cross=0;
    for(let j=lag;j<n;j++){
      total+=x[j]**2+x[j-lag]**2;
      cross+=x[j]*x[j-lag];
    }
    return 2*cross/Math.max(1e-9,total);
  }
  if(amplitude<(slow?3:4.5)||coherence<.6||
     correlation(Math.round(100/frequency))<(slow?.55:.58)||
     correlation(Math.round(50/frequency))>(slow?-.5:-.56))return null;
  const l=spec[peak-1],c=spec[peak],r=spec[peak+1];
  const cycles=(peak+.5*(r-l)/Math.max(1e-9,2*c-l-r))/512;
  let real=0,imag=0;
  for(let i=0;i<n;i++){
    const angle=2*Math.PI*(i-(n-1)/2)*cycles;
    real+=centered[i]*taper[i]*Math.cos(angle);
    imag+=centered[i]*taper[i]*Math.sin(angle);
  }
  return {score:amplitude*coherence,hz:cycles*100/stride,depth:4*Math.hypot(real,imag)/(n-1)};
}

function leadExpression(note,level,first,fft){
  const points=note.curve.slice(first).map(m=>100*(m-note.midi));
  const peak=level.subarray(first,note.curve.length).reduce((a,b)=>Math.max(a,b),0);
  const strong=points.map((_,i)=>level[first+i]>peak*.02);
  const clear=points.filter((_,i)=>strong[i]);
  const start=quantile(points.slice(0,4),.5);
  note.bend=note.vibrato=note.depth=0;
  if(points.length>=24&&clear.length>=16&&Math.abs(start)<60){
    const rise=quantile(clear,.95)-start;
    if(rise>=75&&rise<=375){
      const rising=clear.filter(p=>p-start>.22*rise&&p-start<.82*rise).length;
      const high=points.map((p,i)=>strong[i]&&p-start>.7*rise);
      if(rising>=3&&high.some((_,i)=>high.slice(i,i+10).filter(Boolean).length>=6))note.bend=Math.round(rise);
    }
  }
  for(const stride of [1,3,4]){
    const count=Math.floor((points.length-3)/stride),size=Math.min(stride===1?88:65,count);
    if(size<36)continue;
    const averaged=array(count,i=>{
      let total=0;
      for(let k=0;k<stride;k++)total+=points[2+stride*i+k];
      return total/stride;
    });
    let best=null,accepted=0;
    for(let i=0;;i=Math.min(count-size,i+20)){
      const audible=strong.slice(2+i*stride,2+(i+size)*stride).filter(Boolean).length;
      if(audible>=size*stride*.52){
        const result=leadCycle(averaged.slice(i,i+size),stride,fft);
        if(result){
          accepted++;
          if(!best||result.score>best.score)best=result;
        }
      }
      if(i===count-size)break;
    }
    if(best&&(stride>1||accepted>=2||best.depth>=8)){
      note.vibrato=Math.round(best.hz*10)/10;
      note.depth=Math.round(best.depth);
      break;
    }
  }
}

function trackLead(samples,notes,pitch,tuning,model){
  const level=new Float64Array(pitch.length),fft=fourier(512);
  for(let t=0;t<pitch.length;t++){
    let sum=0;
    for(let i=t*160;i<Math.min(samples.length,t*160+160);i++)sum+=samples[i]**2;
    level[t]=Math.sqrt(sum/160);
  }
  const events=leadAttacks(samples,notes,pitch,level,tuning),result=[];
  joinSlides(samples,pitch,level,events,tuning);
  joinReleases(pitch,level,events,tuning);
  for(let i=0;i<events.length;i++){
    const {frame,string}=events[i],stop=events[i+1]?.frame??pitch.length;
    if(events[i].slide||events[i].drop){
      const note=landingNote(pitch,level,stop,events[i],tuning,fft);
      note.end=Math.min(samples.length/sampleRate,(frame+note.curve.length)/100);
      result.push(note);continue;
    }
    const energy=level.subarray(frame,stop);
    const measured=leadTrace(pitch.subarray(frame,stop),energy,events[i],tuning);
    if(!measured)continue;
    const {curve,midi,first}=measured,end=Math.min(samples.length/sampleRate,(frame+curve.length)/100);
    const note={t:frame/100,midi,string,curve,end};
    leadExpression(note,energy,first,fft);
    const top=quickBend(samples,pitch,frame,note,energy,first,tuning);
    if(!note.vibrato)shortVibrato(samples,frame,note,energy,first,top==null);
    if(top!=null)refineBend(samples,frame,note,energy,first);
    note.curve=curve.map(m=>m==null?null:Math.round(m*1000)/1000);
    result.push(note);
  }
  if(result.some(n=>!n.string)){
    const choices=result.map(n=>({frame:Math.round(n.t*100),midi:n.midi,strength:1,
      strings:array(6,s=>Number(n.string===s+1))}));
    assign(choices,tuning,100);
    result.forEach((n,i)=>n.string||=choices[i].string);
  }
  checkLeadStrings(samples,result,tuning,model);
  for(const note of result)note.fret=note.midi-tuning[note.string-1];
  return result;
}
