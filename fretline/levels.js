// Window boundaries follow the pick, even when the input rate is not a
// multiple of 100. Clip the measurement so the next pick cannot leak in.
function noteLevels(samples,rate,start,stop,size){
  const energy=[0],times=[start],levels=[];
  let k=start,total=0;
  for(let frame=1;frame<=size+2;frame++){
    const until=Math.min(stop,start+Math.floor(frame*rate/100));
    for(;k<until;k++)total+=samples[k]*samples[k];
    energy.push(total);times.push(k);
  }
  for(let i=0;i<size;i++){
    const left=Math.max(0,i-2),right=i+3;
    levels.push(Math.sqrt((energy[right]-energy[left])/Math.max(1,times[right]-times[left])));
  }
  return levels;
}
