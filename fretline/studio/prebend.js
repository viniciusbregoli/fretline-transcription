// Keep the release tests in sync with fretline.prebend. A drop in pitch
// alone is common on pull-offs and the end of a vibrato cycle.
function fallingPitch(pitch,level,frame,midi){
  const voice=pitch.subarray(frame,frame+220);
  if(voice.length<22)return;
  const head=voice.slice(1,9).filter(Number.isFinite);
  if(head.length<5)return;
  const start=quantile(head,.5);
  if(Math.abs(start-midi)>.8)return;
  const mid=voice.findIndex((p,i)=>i>=6&&p<start-.36);
  if(mid<8||mid+9>voice.length)return;
  const range=x=>Math.max(...x)-Math.min(...x),high=voice.subarray(2,mid);
  if(!(range(high)<.72&&Math.max(...high)<start+.43))return;
  let land=mid;
  const stop=Math.min(mid+51,voice.length);
  while(land+8<=stop&&!(range(voice.subarray(land,land+8))<.21))land++;
  if(land+8>stop||!voice.subarray(mid,land).every(Number.isFinite))return;
  let low=quantile(voice.subarray(land,land+8),.5);
  const drop=start-low;
  for(let k=land;k<=land+15&&k+8<=stop;k++){
    const interval=voice.subarray(k,k+8),settled=quantile(interval,.5);
    if(range(interval)<.075&&settled>low-.45&&settled<=low+.06){
      low=settled;break;
    }
  }
  const height=start-low,anchor=Math.round(low);
  if(!(height>=.68&&height<=3.75&&start>anchor+.50&&Math.abs(low-anchor)<.40&&anchor>=41&&anchor<=86))return;
  if(voice.subarray(land,land+18).some(v=>v>low+.45))return;
  const a=2+high.findLastIndex(p=>p>start-.13*height);
  if(a<2)return;
  const width=voice.subarray(a,land+8).findIndex(p=>p<start-.88*drop);
  if(width<6||width>45)return;
  const b=a+width;
  let last=0,bursts=0,peak=0;
  for(let j=a;j<=b+1;j++){
    const step=voice[j-1]-voice[j];
    if(!(step>-.08))return;
    bursts+=Math.max(0,step-last);peak=Math.max(peak,step);last=step;
  }
  if(bursts>=.235*height||bursts-peak>=.05*height)return;
  const sound=level.subarray(frame+a-1,frame+b+2),floor=width===6?.5:.4;
  if(Math.min(...sound)<.34*Math.max(...sound)||sound.at(-1)+sound.at(-2)<floor*(sound[0]+sound[1])||
    sound.at(-2)<Math.max(1e-5,.07*Math.max(...level.subarray(frame,frame+b))))return;
  return {a:frame+a,b:frame+land,anchor,cents:Math.round(100*height)};
}

function joinReleases(pitch,level,events,tuning){
  for(let i=0;i<events.length;i++){
    const current=events[i];
    if(current.slide)continue;
    const {frame,midi}=current;
    const drop=fallingPitch(pitch,level,frame,midi);
    if(!drop)continue;
    const {a,b,anchor}=drop;
    let j=i+1;
    while(j<events.length){
      const e=events[j];
      if(e.frame<a-4||e.frame>b+5||e.midi<anchor||e.midi>midi||e.slide)break;
      j++;
    }
    if(events[j]?.frame<b+8)continue;
    let string=current.string;
    const legal=array(6,k=>k+1).filter(s=>anchor>tuning[s-1]&&anchor<=tuning[s-1]+22);
    if(!legal.includes(string)){
      const target=j>i+1?events[j-1].string:null;
      const cost=s=>Math.abs(s-(string||3));
      string=legal.includes(target)?target:legal.reduce((u,v)=>cost(u)<=cost(v)?u:v);
    }
    events.splice(i,j-i,{frame,midi:anchor,string,drop});
  }
}
