// The 40 ms pitch estimate blurs adjacent frets. Compare samples one local
// period apart, then fit a pitch correction in overlapping 5 ms windows.
function fretStep(samples,pitch,a,b,midi,distance){
  const blocks=[];
  let sum=0;
  for(let i=a-1;i<=b;i++){
    for(let k=0;k<160;k+=40){
      let error=0,power=0,cross=0,square=0;
      for(let j=k;j<k+40;j++){
        const guide=pitch[i]+(pitch[i+1]-pitch[i])*j/160;
        const half=sampleRate/880*2**((69-guide)/12);
        const center=i*160+j,left=center-half,right=center+half;
        const l=Math.floor(left),r=Math.floor(right);
        const u=samples[l+1]-samples[l],v=samples[r+1]-samples[r];
        const x=samples[l]+(left-l)*u,y=samples[r]+(right-r)*v;
        const slope=(u+v)*half*Math.LN2/12;
        error+=(x-y)**2;
        power+=x*x+y*y;
        cross+=(x-y)*slope;
        square+=slope*slope;
      }
      const guide=pitch[i]+(pitch[i+1]-pitch[i])*k/160;
      sum+=power;
      blocks.push({error,power,cross,square,guide});
    }
  }
  const floor=(2*sum-blocks[0].power-blocks.at(-1).power)/(2*(blocks.length-1))+1e-12;
  const low=Math.min(midi,midi+distance),high=Math.max(midi,midi+distance);
  let peak=0,previous=null,jump=0;
  for(let k=1;k<blocks.length;k++){
    const x=blocks[k-1],y=blocks[k];
    peak=Math.max(peak,(x.error+y.error)/Math.max(floor,x.power+y.power));
    if(k<4||k>blocks.length-4)continue;
    const fit=limit(y.guide-(x.cross+y.cross)/Math.max(1e-9,x.square+y.square),low-.4,high+.4);
    if(previous!=null)jump=Math.max(jump,Math.abs(fit-previous));
    previous=fit;
  }
  return peak>=.004&&peak<(Math.abs(distance)===1?.17:.38)&&jump>=.18&&(Math.abs(distance)!==2||jump<.72);
}

function* slideCrossings(samples,pitch,level){
  const steady=new Uint8Array(pitch.length);
  for(let i=0;i+3<pitch.length;i++){
    const p=pitch.subarray(i,i+4);
    steady[i]=Math.max(...p)-Math.min(...p)<.2;
  }
  const targets=[];
  for(let i=0;i+9<pitch.length;i++)if(steady.subarray(i,i+7).every(Boolean))targets.push(i);
  let j=0;
  for(let a=4;a+2<pitch.length;a++){
    if(!steady[a-3]||steady[a-2])continue;
    while(j<targets.length&&targets[j]<a+2)j++;
    if(j===targets.length)return;
    const b=targets[j];
    if(b-a>60)continue;
    const start=quantile(pitch.subarray(a-3,a+1),.5),stop=quantile(pitch.subarray(b,b+6),.5);
    const midi=Math.round(start),goal=Math.round(stop),distance=goal-midi,size=Math.abs(distance);
    if(!size||size>11||Math.abs(start-midi)>.4||Math.abs(stop-goal)>.4||
       Math.abs(stop-start-distance)>.34||b-a<2*size||b-a>10*size)continue;
    const steps=array(b-a,i=>(pitch[a+i+1]-pitch[a+i])*Math.sign(distance));
    const speed=Math.max(...steps);
    if(!(Math.min(...steps)>-.27&&speed>=.235&&speed<.86)||(size===2&&b-a<5))continue;
    const before=(level[a-2]+level[a-1]+level[a])/3,after=(level[b]+level[b+1]+level[b+2])/3;
    if(before<=1e-5||after/before<=.16||after/before>=1.45||
       Math.min(...level.subarray(a-2,b+3))<.14*Math.max(before,after))continue;
    if(fretStep(samples,pitch,a,b,midi,distance))yield {a,b,midi,goal,distance,speed};
  }
}

function approachesFret(pitch,frame,a,b,distance){
  if(Math.abs(distance)>2||a-frame<11)return true;
  const median=(i,j)=>quantile(pitch.subarray(i,j),.5);
  const sign=Math.sign(distance);
  const shift=sign*(median(Math.max(a-16,frame+2),a-6)-median(a-3,a));
  const interval=sign*(median(b,b+6)-median(a-3,a+1))-Math.abs(distance);
  if(Math.abs(distance)===1)return shift>.014&&interval<.5*shift;
  return shift>-.01&&(shift>.008||interval<.01||b-a>=6);
}

function joinSlides(samples,pitch,level,events,tuning){
  let pos=0,last=-1;
  for(const {a,b,midi,goal,distance,speed} of slideCrossings(samples,pitch,level)){
    if(a<=last)continue;
    const low=Math.min(midi,goal),high=Math.max(midi,goal);
    const legal=array(6,i=>i+1).filter(s=>low>tuning[s-1]&&high<=tuning[s-1]+22);
    if(!legal.length)continue;
    while(pos<events.length&&events[pos].frame<a-2)pos++;
    let i=pos-1;
    if(events[pos]?.frame<=a&&events[pos].midi===midi)i=pos;
    let frame,string,end;
    const pick=events[i];
    if(pick&&pick.frame>=Math.max(last+1,a-120)&&(pick.midi===midi||
       (a-pick.frame<=9&&pick.midi>=low&&pick.midi<=high))){
      ({frame,string}=pick);end=i+1;
    }else{
      i=end=pos;
      if(Math.abs(distance)===1&&!(events[pos]?.frame<=b+3&&events[pos].midi===goal))continue;
      const near=level.subarray(Math.max(0,a-18),a+1),peak=Math.max(...near);
      frame=a-near.length+1+near.findIndex(v=>v>.2*peak);
      if(frame<3||a-frame<3||Math.max(...level.subarray(frame-3,frame))>.25*peak)continue;
      if(i&&frame<events[i-1].frame+6)continue;
    }
    if(frame>=4&&(!i||frame>events[i-1].frame+6)&&level[frame-1]>.3*level[frame]&&
       Math.max(...level.subarray(frame-4,frame-1))<.2*level[frame-1])frame--;
    if(frame<=last||a-frame>120||!pitch.subarray(frame+2,a+1).every(m=>Math.abs(m-midi)<.6))continue;
    if(!approachesFret(pitch,frame,a,b,distance))continue;
    if(distance< -1&&a-frame<=4&&speed<.35)continue;
    while(events[end]?.frame<=b+3&&events[end].midi>=low&&events[end].midi<=high)end++;
    if(events[end]?.frame<b+6)continue;
    if(!legal.includes(string)){
      const target=i<end?events[end-1].string:null;
      const cost=s=>Math.abs(s-(string||3));
      string=legal.includes(target)?target:legal.reduce((u,v)=>cost(u)<=cost(v)?u:v);
    }
    events.splice(i,end-i,{frame,midi,string,slide:{a,b,distance}});
    pos=i+1;last=b+5;
  }
}

function landingNote(pitch,level,stop,event,tuning,fft){
  const {frame,midi,string}=event;
  const {a,b,distance=0,cents=0}=event.slide||event.drop;
  const target=midi+distance,energy=level.subarray(b,stop);
  const tail=leadTrace(pitch.subarray(b,stop),energy,{string,midi:target},tuning);
  const held={midi:target,curve:tail?.curve??Array.from(pitch.subarray(b,b+6))};
  leadExpression(held,energy,0,fft);
  const before=Array.from(pitch.subarray(frame,b),(m,i)=>
    !Number.isFinite(m)||(frame+i<a&&Math.abs(m-(midi+cents/100))>.6)?null:m);
  const curve=before.concat(held.curve).map(m=>m==null?null:Math.round(m*1000)/1000);
  const motion=distance?{slide:distance}:{prebend:cents};
  return {t:frame/100,midi,string,curve,...motion,bend:0,vibrato:held.vibrato,depth:held.depth};
}
