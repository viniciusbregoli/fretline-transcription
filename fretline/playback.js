// Both synthetic takes use the same pluck envelope so only intonation changes.
function synthesize(expressive,only=null){
  const from=only===null?0:notes[only].t,until=only===null?duration:end(only);
  const rate=22050, count=Math.ceil((until-from)*rate),samples=new Float32Array(count);
  notes.forEach((n,i)=>{
    if(only!==null&&only!==i)return;
    const start=Math.round((n.t-from)*rate),stop=Math.min(count,Math.round((end(i)-from)*rate));
    // Long releases and vibrato need to remain audible in both listening modes.
    const decay=Math.min(2.9,3.2/Math.max(.01,end(i)-n.t));
    let phase=0,f=hz(n.midi);
    for(let k=start;k<stop;k++){
      const t=(k-start)/rate,frame=(from+k/rate)/hop;
      if(expressive&&k%16===0){
        const m=pitchAt(i,Math.round(frame));
        if(m!=null&&Math.abs(m-n.midi)<=4)f+=.24*(hz(m)-f);
      }
      phase+=2*Math.PI*f/rate;
      const envelope=Math.min(1,t*280,(stop-k)/rate*75)*Math.exp(-decay*t);
      const overtone=(.44*Math.sin(2*phase)+.27*Math.sin(3*phase)+.1*Math.sin(5*phase))*Math.exp(-7*t);
      samples[k]+=envelope*(Math.sin(phase)+overtone);
    }
  });
  return {samples,rate};
}

function playbackWave({samples,rate},normalize=true){
  const buffer=new ArrayBuffer(44+2*samples.length),view=new DataView(buffer);
  function text(at,s){for(let i=0;i<s.length;i++)view.setUint8(at+i,s.charCodeAt(i))}
  function u32(at,n){view.setUint32(at,n,true)}
  function u16(at,n){view.setUint16(at,n,true)}
  text(0,"RIFF");u32(4,36+2*samples.length);text(8,"WAVEfmt ");u32(16,16);u16(20,1);u16(22,1);
  u32(24,rate);u32(28,2*rate);u16(32,2);u16(34,16);text(36,"data");u32(40,2*samples.length);
  let gain=32768;
  if(normalize){
    let peak=1e-5;
    for(const sample of samples)peak=Math.max(peak,Math.abs(sample));
    gain=28000/peak;
  }
  for(let k=0;k<samples.length;k++)view.setInt16(44+2*k,clamp(samples[k]*gain,-32768,32767),true);
  return new Blob([buffer],{type:"audio/wav"});
}

// Paired examples are always mono, 16-bit PCM with the header from audio_uri.
function exampleWave(uri){
  const raw=atob(uri.slice(uri.indexOf(",")+1));
  const buffer=Uint8Array.from(raw,c=>c.charCodeAt(0)).buffer;
  const view=new DataView(buffer);
  const samples=new Float32Array((buffer.byteLength-44)/2);
  for(let i=0;i<samples.length;i++)samples[i]=view.getInt16(44+2*i,true)/32768;
  return {rate:view.getUint32(24,true),samples};
}

function together(target,other){
  // Render a single stream so loops and speed changes cannot drift apart.
  const mixed=new Float32Array(other.samples.length);
  function gain(samples){
    let power=0;
    for(const x of samples)power+=x*x;
    return 1/Math.max(1e-5,Math.sqrt(power/samples.length));
  }
  const front=gain(target.samples),back=.64*gain(other.samples);
  for(let i=0;i<mixed.length;i++){
    const at=i*target.rate/other.rate,k=Math.floor(at);
    const a=target.samples[k]??0,b=target.samples[k+1]??a;
    mixed[i]=front*(a+(b-a)*(at-k))+back*other.samples[i];
  }
  return {samples:mixed,rate:other.rate};
}

function playbackSource(){
  if(mix==="other")return song.partner.audio;
  if(mode==="original"&&mix==="single")return song.audio;
  const key=mode+mix;
  if(!sources.has(key)){
    const active=mode==="original"?exampleWave(song.audio):synthesize(mode==="curve");
    const rendered=mix==="both"?together(active,exampleWave(song.partner.audio)):active;
    sources.set(key,URL.createObjectURL(playbackWave(rendered)));
  }
  return sources.get(key);
}

function refreshAudio(time,playing){
  audio.pause();
  audio.src=playbackSource();
  audio.playbackRate=speed;
  audio.currentTime=clamp(time,0,duration);
  for(const id of ["original","tab","curve"])$(id).setAttribute("aria-pressed",mode===id&&mix!=="other");
  $("both").setAttribute("aria-pressed",mix==="both");
  $("backing").setAttribute("aria-pressed",mix==="other");
  if(playing)play();
  draw();
}

function selectMode(id){
  if(mode===id&&mix!=="other")return;
  mode=id;
  if(mix==="other")mix="single";
  refreshAudio(audio.currentTime,!audio.paused);
}

function selectMix(id){
  if(!song.partner)return;
  mix=mix===id?"single":id;
  refreshAudio(audio.currentTime,!audio.paused);
}
