let capture=null,takeFile=null,previewUrl=null;

// Run in an AudioWorklet. A silent output avoids sending a guitar input back
// to the speakers. Flush the last partial block before releasing the device.
function registerInput(){
  class Input extends AudioWorkletProcessor{
    constructor(){
      super();
      this.block=new Float32Array(2048);
      this.used=0;
      this.port.onmessage=()=>{
        this.done=true;
        if(this.used)this.port.postMessage(this.block.slice(0,this.used));
        this.port.postMessage(null);
      };
    }
    process([channels]){
      if(this.done)return false;
      if(!channels.length)return true;
      for(let i=0;i<channels[0].length;i++){
        let value=0;
        for(const channel of channels)value+=channel[i];
        this.block[this.used++]=value/channels.length;
        if(this.used===this.block.length){
          this.port.postMessage(this.block,[this.block.buffer]);
          this.block=new Float32Array(2048);
          this.used=0;
        }
      }
      return true;
    }
  }
  registerProcessor("guitar-input",Input);
}

function livePitch(samples,rate){
  // Downsample a short window for the monitor only. The recording keeps the
  // original samples for calibration, transcription and WAV export.
  const step=Math.max(1,Math.round(rate/12000)),sr=rate/step;
  const x=new Float32Array(Math.floor(samples.length/step));
  let mean=0;
  for(let i=0;i<x.length;i++){
    for(let j=0;j<step;j++)x[i]+=samples[i*step+j]/step;
    mean+=x[i];
  }
  for(let i=0;i<x.length;i++)x[i]-=mean/x.length;
  const first=Math.floor(sr/1500),last=Math.ceil(sr/75);
  const scores=new Float32Array(last+2);
  for(let lag=first-1;lag<=last+1;lag++){
    let cross=0,power=0;
    for(let i=lag;i<x.length;i++){
      cross+=x[i]*x[i-lag];
      power+=x[i]*x[i]+x[i-lag]*x[i-lag];
    }
    if(power<x.length*1e-7)return null;
    scores[lag]=2*cross/power;
  }
  const threshold=Math.max(.65,.82*Math.max(...scores));
  for(let i=first;i<=last;i++){
    const a=scores[i-1],b=scores[i],c=scores[i+1];
    if(b>=threshold&&b>a&&b>=c){
      const lag=i+.5*(c-a)/(2*b-a-c);
      return 69+12*Math.log2(sr/lag/440);
    }
  }
  return null;
}

function tuner(pitch,peaks){
  const {w,h,line,dot}=canvas("micTrace");
  const cents=pitch==null?0:Math.round(100*(pitch-Math.round(pitch)));
  const color=Math.abs(cents)<=5?mint:gold;
  $("micPitch").textContent=pitch==null?"··":nameOf(Math.round(pitch));
  $("micOffset").textContent=pitch==null?"":hz(pitch).toFixed(1)+" Hz · "+(cents>0?"+":"")+cents+"¢";
  $("micOffset").style.color=color;
  for(let i=0;i<peaks.length;i++){
    const x=w-(peaks.length-i)*3,y=Math.min(23,Math.sqrt(peaks[i])*32);
    line(x,25-y,x,25+y,"#72b692",1.6);
  }
  for(let k=-10;k<=10;k++){
    const x=w/2+(w-12)*k/20;
    line(x,h-(k%5===0?16:7),x,h-1,k===0?mint:dim);
  }
  if(pitch==null)return;
  const x=w/2+(w-12)*cents/100;
  dot(x,h-22,4,color);
  line(x,h-22,x,h-1,color,2);
}

function recordView(stage){
  $("recorder").hidden=false;
  $("recorder").dataset.state=stage;
  $("importTitle").textContent=practice.open?"Record your version":calibrating?"Record open strings":"Record a take";
  for(const id of ["fileHint","pick","fileName","clearGuitar","micOpen","progress","unsaved","saveFirst","replace"])$(id).hidden=true;
  $("cancelFile").firstChild.textContent="Cancel ";
  $("calibrationHint").hidden=true;
  $("leadChoice").hidden=calibrating||practice.open||stage==="waiting"||stage==="recording";
  $("fileStage").textContent=$("fileError").textContent="";
  $("micLabel").textContent={ready:"Ready",waiting:"Waiting for input",recording:"Recording",review:"Playback"}[stage];
  const review=stage==="review";
  $("micPreview").hidden=$("micUse").hidden=$("micSave").hidden=$("micRetry").hidden=!review;
  $("micStart").hidden=stage!=="ready";
  $("micStop").hidden=stage!=="recording";
  $("micUse").firstChild.textContent=practice.open?"Compare ":calibrating?"Calibrate ":"Transcribe ";
  $("micHint").textContent=review?"Your microphone is off. Listen back or save the WAV.":
    calibrating?"Play low E, A, D, G, B, high E. Let each string ring for a second, then mute it.":
    practice.open?"Play "+$("practiceTitle").textContent+" once. Press Space to start or stop. Audio stays on this device.":
    stage==="recording"?"Play a single guitar. Press Space to finish.":"Recording starts when you allow microphone access. Audio stays on this device.";
  $(({ready:"micStart",waiting:"cancelFile",recording:"micStop",review:"micUse"})[stage]).focus();
}

function showRecorder(){
  closeRecorder();
  recordView("ready");
  $("micTime").textContent=clock(0);
  tuner(null,[]);
}

function releaseInput(session){
  if(capture===session)capture=null;
  clearTimeout(session.timer);
  for(const track of session.stream?.getTracks()??[])track.stop();
  session.input?.disconnect();
  session.node?.disconnect();
  session.context?.close().catch(()=>{});
}

function closeRecorder(){
  if(capture)releaseInput(capture);
  $("micPreview").pause();
  $("micPreview").removeAttribute("src");
  if(previewUrl)URL.revokeObjectURL(previewUrl);
  previewUrl=takeFile=null;
}

function reviewTake(){
  recordView("review");
  $("micPreview").src=previewUrl;
}

function finishCapture(session){
  if(capture!==session)return;
  releaseInput(session);
  if(session.length<session.rate*.1){
    showRecorder();
    $("fileError").textContent="The take is too short. Record a longer phrase.";
    return;
  }
  const samples=new Float32Array(session.length);
  let at=0;
  for(const block of session.blocks){samples.set(block,at);at+=block.length}
  const wav=playbackWave({samples,rate:session.rate},false);
  takeFile=new File([wav],"Guitar take.wav",{type:"audio/wav"});
  previewUrl=URL.createObjectURL(takeFile);
  reviewTake();
}

function stopCapture(){
  const session=capture;
  if(!session?.node||session.ending)return;
  session.ending=true;
  session.node.port.postMessage("stop");
  // An unplugged device can suspend the audio thread before it replies.
  session.timer=setTimeout(()=>finishCapture(session),300);
}

async function startCapture(){
  if(capture)return;
  const session=capture={blocks:[],length:0,peaks:[]};
  recordView("waiting");
  try{
    if(!navigator.mediaDevices?.getUserMedia||!window.AudioWorkletNode)throw new Error("unsupported");
    const context=session.context=new AudioContext();
    const stream=await navigator.mediaDevices.getUserMedia({
      audio:{echoCancellation:false,noiseSuppression:false,autoGainControl:false,channelCount:1}
    });
    if(capture!==session){for(const track of stream.getTracks())track.stop();return}
    session.stream=stream;
    session.rate=context.sampleRate;
    // Worklets loaded from a file can reject blob URLs with an opaque origin.
    const url="data:text/javascript,"+encodeURIComponent("("+registerInput.toString()+")()");
    await Promise.all([context.resume(),context.audioWorklet.addModule(url)]);
    if(capture!==session)return;
    if(!stream.getAudioTracks().some(track=>track.readyState==="live"))throw new Error("Input disconnected");
    const input=session.input=context.createMediaStreamSource(stream);
    const node=session.node=new AudioWorkletNode(context,"guitar-input");
    const recent=new Float32Array(Math.max(2048,Math.ceil(session.rate*.065)));
    node.port.onmessage=({data})=>{
      if(capture!==session)return;
      if(!data){finishCapture(session);return}
      session.blocks.push(data);
      session.length+=data.length;
      recent.copyWithin(0,data.length);
      recent.set(data,recent.length-data.length);
      let peak=0;
      for(const value of data)peak=Math.max(peak,Math.abs(value));
      session.peaks.push(peak);
      if(session.peaks.length>160)session.peaks.shift();
      $("micTime").textContent=clock(session.length/session.rate);
      tuner(livePitch(recent,session.rate),session.peaks);
    };
    node.onprocessorerror=()=>finishCapture(session);
    for(const track of stream.getTracks())track.onended=()=>{if(capture===session)stopCapture()};
    input.connect(node).connect(context.destination);
    recordView("recording");
  }catch(error){
    if(capture!==session)return;
    showRecorder();
    $("fileError").textContent=error.name==="NotAllowedError"?
      "Microphone access was denied. Allow access in your browser or open an audio file.":
      "Cannot start the microphone in this browser. Try a different input or open an audio file.";
  }
}

$("micOpen").onclick=showRecorder;
$("micStart").onclick=startCapture;
$("micStop").onclick=stopCapture;
$("micRetry").onclick=showRecorder;
$("micUse").onclick=()=>{
  $("micPreview").pause();
  requestImport(takeFile);
};
$("micSave").onclick=()=>{
  const link=document.createElement("a");
  link.download=takeFile.name;link.href=previewUrl;link.click();
};
importer.addEventListener("keydown",event=>{
  if(event.metaKey||event.ctrlKey||event.altKey||event.target===$("micPreview"))return;
  const mode=({g:"leadMode",u:"pairsMode"})[event.key.toLowerCase()];
  if(mode&&!$("leadChoice").hidden){
    event.preventDefault();
    if(!event.repeat)$(mode).click();
    return;
  }
  if($("leadChoice").contains(event.target)&&event.key===" ")return;
  const button=({" ":capture?"micStop":"micStart",w:"micSave",n:takeFile?"micRetry":"micOpen",t:"micUse"})[event.key.toLowerCase()];
  if(!button||!$(button).offsetWidth)return;
  event.preventDefault();
  if(!event.repeat)$(button).click();
});
window.addEventListener("pagehide",()=>{if(importer.open)closeImport()});
