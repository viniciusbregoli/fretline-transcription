// A strum contributes one attack. Bass notes, longer gaps and chords give
// a little more evidence of a pulse than a run of upper-string ornaments.
function pulsePicks(list){
  const groups=[];
  for(const n of list){
    const p=groups.at(-1),length=n.end-n.t;
    if(!p||n.t-p.t>.046)groups.push({t:n.t,midi:n.midi,size:1,length});
    else{
      p.midi=Math.min(p.midi,n.midi);
      p.size++;
      p.length=Math.max(p.length,length);
    }
  }
  let energy=0;
  for(const [i,p] of groups.entries()){
    const gap=p.t-(groups[i-1]?.t??p.t-.5);
    p.weight=1+.25*(p.size-1)+.35*(p.midi<51)+.35*Math.min(.75,p.length)+.6*Math.min(.75,gap);
    energy+=p.weight;
  }
  for(const p of groups)p.weight/=energy;
  return groups;
}

function pulseStrength(picks,bpm){
  const phase=2*Math.PI*bpm/60;
  let x1=0,y1=0,x2=0,y2=0,x3=0,y3=0,x4=0,y4=0,x6=0,y6=0;
  for(const {t,weight} of picks){
    const x=Math.cos(phase*t),y=Math.sin(phase*t);
    const c=2*x*x-1,s=2*x*y,u=x*c-y*s,v=y*c+x*s;
    x1+=x*weight;y1+=y*weight;
    x2+=c*weight;y2+=s*weight;
    x3+=u*weight;y3+=v*weight;
    x4+=(2*c*c-1)*weight;y4+=2*c*s*weight;
    x6+=(2*u*u-1)*weight;y6+=2*u*v*weight;
  }
  // Allow subdivisions to carry the pulse even when the beat itself is
  // sparse. The broad tempo preference breaks half and double time ties.
  const prior=.42+.58*Math.exp(-.5*(Math.log2(bpm/109)/.46)**2);
  return prior*(.74*Math.hypot(x1,y1)+.89*Math.hypot(x2,y2)+.59*Math.hypot(x3,y3)+
    .65*Math.hypot(x4,y4)+.2*Math.hypot(x6,y6));
}

function estimatePulse(list){
  const picks=pulsePicks(list.filter(n=>n.t<list[0].t+60));
  const span=picks.at(-1).t-picks[0].t;
  const anchor=picks[0].t<=.09?0:picks[0].t;
  const free={bpm:100,beats:4,anchor,free:true};
  if(picks.length<8||span<2)return free;
  let best=0,bpm=100;
  for(let tenth=500;tenth<=2160;tenth++){
    const power=pulseStrength(picks,tenth/10);
    if(power>best){best=power;bpm=tenth/10}
  }
  if(best<.18+2.1/Math.sqrt(picks.length))return free;
  if(Math.abs(bpm-Math.round(bpm))*span<7.5)bpm=Math.round(bpm);
  return {bpm,beats:4,anchor};
}
