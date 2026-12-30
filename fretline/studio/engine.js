function resample(input,rate){
  if(rate===sampleRate)return input;
  if(rate<sampleRate)throw new Error("Use audio sampled at 16 kHz or higher.");
  function gcd(a,b){return b?gcd(b,a%b):a}
  const divisor=gcd(rate,sampleRate);
  const up=sampleRate/divisor,down=rate/divisor,radius=Math.ceil(8*down/up);
  const sinc=x=>x===0?1:Math.sin(Math.PI*x)/(Math.PI*x);
  const kernels=array(up,p=>{
    const taps=array(2*radius+1,i=>{
      const u=(p/up+radius-i)*up/down;
      return Math.abs(u)<8?sinc(u)*sinc(u/8):0;
    });
    const sum=taps.reduce((a,b)=>a+b,0);
    return Float32Array.from(taps,x=>x/sum);
  });
  const result=new Float32Array(Math.ceil(input.length*up/down));
  for(let t=0;t<result.length;t++){
    const first=Math.floor(t*down/up)-radius,taps=kernels[(t*down)%up];
    let total=0;
    for(let i=0;i<taps.length;i++)total+=(input[first+i]??0)*taps[i];
    result[t]=total;
  }
  return result;
}

function envelope(samples){
  const count=Math.min(1600,samples.length);
  const size=Math.floor(samples.length/count),extra=samples.length%count;
  let offset=0;
  return array(count,i=>{
    let max=0;
    const end=offset+size+(i<extra?1:0);
    while(offset<end)max=Math.max(max,Math.abs(samples[offset++]));
    return Math.round(max*10000)/10000;
  });
}

function dynamics(samples,rate,notes){
  let peak=1e-8;
  for(const note of notes){
    const start=Math.round(note.t*rate),stop=Math.min(samples.length,Math.round(note.end*rate));
    note.levels=noteLevels(samples,rate,start,stop,note.curve.length);
    for(const rms of note.levels)peak=Math.max(peak,rms);
  }
  for(const note of notes){
    note.levels=note.levels.map(v=>Math.round(1000*v/peak));
    note.velocity=Math.max(1,Math.round(112*Math.sqrt(Math.max(0,...note.levels.slice(0,12))/1000)));
  }
}

function transcribe(samples,rate,model,progress,lead=false,pairs=false){
  progress("Reading audio",.02);
  const duration=samples.length/rate;
  if(!Number.isFinite(duration)||duration<.1)throw new Error("Choose a longer recording.");
  const mono=resample(samples,rate);
  progress("Measuring overtones",.08);
  const features=spectrum(mono,model);
  const scores=predict(features,model,f=>progress("Finding notes",.19+.6*f));
  const notes=decode(scores,model,duration,mono,pairs);
  progress(lead?"Following the lead guitar":"Following pitch on each string",.82);
  const performance=notes.length||lead?track(mono,notes,lead,model.openStrings,pairs,model):[];
  if(!performance.length)throw new Error("No guitar notes detected. Try a louder, isolated guitar take.");
  if(lead)dynamics(samples,rate,performance);
  progress("Preparing playback",.98);
  return {duration,hop:.01,pitch:[],peaks:envelope(samples),notes:performance,lead,pairs};
}

self.onmessage=({data})=>{
  try{
    if(data.calibrate){
      const profile=calibrate(resample(data.samples,data.rate),data.model.openStrings);
      self.postMessage({profile});
      return;
    }
    const update=(label,value)=>self.postMessage({label,value});
    const result=transcribe(data.samples,data.rate,data.model,update,data.lead,data.pairs);
    self.postMessage({result});
  }catch(error){
    self.postMessage({error:error.message});
  }
};
