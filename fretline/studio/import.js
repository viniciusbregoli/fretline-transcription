const importer=$("import"),picker=$("localFile");
let studioModel=JSON.parse($("weights").textContent);
let worker=null,importId=0,pendingFile=null,returnFocus=null;
let calibrating=false;

function setProfile(profile){
  studioModel.profile=profile;
  // Save only the coefficients. An imported calibration take stays out of the copy.
  shell.querySelector("#weights").textContent=JSON.stringify(studioModel);
  $("instrument").firstChild.textContent=profile?"Guitar calibrated ":"Calibrate guitar ";
}
setProfile(studioModel.profile??null);

// Match Python exactly on PCM WAV files. Let the browser handle other codecs.
function pcmWav(buffer,playback=false){
  if(buffer.byteLength<44)return null;
  const view=new DataView(buffer);
  if(view.getUint32(0)!==0x52494646||view.getUint32(8)!==0x57415645)return null;
  let channels,rate;
  for(let pos=12;pos+8<=buffer.byteLength;){
    const id=view.getUint32(pos),length=view.getUint32(pos+4,true);
    pos+=8;
    if(pos+length>buffer.byteLength)return null;
    if(id===0x666d7420){
      if(length<16||view.getUint16(pos,true)!==1||view.getUint16(pos+14,true)!==16)return null;
      channels=view.getUint16(pos+2,true);
      rate=view.getUint32(pos+4,true);
      if(!channels||rate<16000||rate>384000)return null;
    }else if(id===0x64617461&&channels){
      const samples=new Float32Array(Math.floor(length/(2*channels)));
      if(playback&&channels===2){
        const right=new Float32Array(samples.length);
        for(let i=0;i<samples.length;i++){
          samples[i]=view.getInt16(pos+4*i,true)/32768;
          right[i]=view.getInt16(pos+4*i+2,true)/32768;
        }
        return {samples,right,rate};
      }
      for(let i=0;i<samples.length;i++){
        let sum=0;
        for(let c=0;c<channels;c++)sum+=view.getInt16(pos+2*(i*channels+c),true);
        samples[i]=sum/(32768*channels);
      }
      return {samples,rate};
    }
    pos+=length+(length%2);
  }
  return null;
}

async function decodeFile(file,playback=false){
  const buffer=await file.arrayBuffer();
  const wav=pcmWav(buffer,playback);
  if(wav)return wav;
  // Keep the stereo field and high partials for editing. The network uses mono at 16 kHz.
  const context=new OfflineAudioContext(1,1,playback?48000:16000);
  let decoded;
  try{decoded=await context.decodeAudioData(buffer)}
  catch{throw new Error("Cannot decode this file. Try a WAV or MP3 recording.")}
  if(playback&&decoded.numberOfChannels===2){
    return {samples:decoded.getChannelData(0),right:decoded.getChannelData(1),rate:decoded.sampleRate};
  }
  const samples=new Float32Array(decoded.length);
  for(let c=0;c<decoded.numberOfChannels;c++){
    const channel=decoded.getChannelData(c);
    for(let i=0;i<samples.length;i++)samples[i]+=channel[i]/decoded.numberOfChannels;
  }
  return {samples,rate:decoded.sampleRate};
}

function audioData(file){
  return new Promise((resolve,reject)=>{
    const reader=new FileReader();
    reader.onerror=()=>reject(new Error("Could not read the audio file."));
    reader.onload=()=>resolve(reader.result);
    reader.readAsDataURL(file);
  });
}

function cancelImport(){
  importId++;
  worker?.terminate();
  worker=null;
  pendingFile=null;
  picker.value="";
}
function importView(stage){
  const running=stage==="running",confirm=stage==="confirm";
  $("recorder").hidden=true;
  $("cancelFile").firstChild.textContent=takeFile?"Back ":"Cancel ";
  $("fileName").hidden=false;
  $("micOpen").hidden=stage!=="choose";
  $("leadChoice").hidden=calibrating||practice.open||running||confirm;
  $("importTitle").textContent=practice.open?"Compare a take":calibrating?"Calibrate your guitar":
    studioModel.profile?"Open a recording with calibration":"Open a guitar recording";
  $("fileHint").textContent=practice.open?
    "Choose a recording of one note. Your performance and tab stay open. The comparison is temporary.":
    library?"Drop a guitar recording here or choose a file. Press A to change guitars. Takes stay in this tab until you reload.":
    "Drop an audio file here or choose one from your device. Transcription runs in this browser. Your recording stays on this device.";
  $("fileHint").hidden=running||confirm||calibrating;
  $("calibrationHint").hidden=running||!calibrating;
  $("clearGuitar").hidden=running||!calibrating||!studioModel.profile;
  $("unsaved").hidden=$("saveFirst").hidden=$("replace").hidden=!confirm;
  $("progress").hidden=!running;
  $("pick").hidden=running||confirm;
  $("fileStage").textContent="";
  $("fileError").textContent="";
  $("progress").value=0;
  $(running?"cancelFile":confirm?"saveFirst":"pick").focus();
}
$("leadMode").onchange=()=>{if($("leadMode").checked)$("pairsMode").checked=false};
$("pairsMode").onchange=()=>{if($("pairsMode").checked)$("leadMode").checked=false};
function openRecording(file,calibration=false,record=false,lead=!library&&song.lead,pairs=!library&&song.pairs){
  if(importer.open||dialog.open||ear.open||shape.open||notePanel.open||sheet.open||library?.open)return;
  stopAudition();
  if(practice.open)stopPractice();
  calibrating=calibration;
  $("leadMode").checked=practice.open||Boolean(lead);
  $("pairsMode").checked=!$("leadMode").checked&&Boolean(pairs);
  returnFocus=dialog.contains(document.activeElement)?focusBeforeDialog:document.activeElement;
  audio.pause();
  $("fileName").textContent="";
  importer.showModal();
  importView("choose");
  if(record)showRecorder();
  if(file)requestImport(file);
}
function requestImport(file){
  if(!file||worker)return;
  pendingFile=file;
  $("fileName").textContent=file.name;
  if(!library&&!practice.open&&!calibrating&&hasEdits())importView("confirm");
  else startImport();
}
async function startImport(){
  const file=pendingFile,id=++importId;
  if(!file)return;
  importView("running");
  $("fileStage").textContent="Reading recording";
  function fail(message){
    if(id!==importId)return;
    cancelImport();
    if(takeFile)reviewTake();
    else importView("choose");
    $("fileError").textContent=message;
  }
  try{
    const {samples,rate}=await decodeFile(file);
    if(id!==importId)return;
    if(calibrating)$("fileStage").textContent="Measuring the six strings";
    const source=new Blob([$("transcriber").textContent],{type:"text/javascript"});
    const url=URL.createObjectURL(source);
    try{worker=new Worker(url)}
    finally{URL.revokeObjectURL(url)}
    worker.onerror=()=>fail("This browser blocked local transcription. Open the saved HTML in a browser that allows workers.");
    worker.onmessage=async({data})=>{
      if(id!==importId)return;
      if(data.error){fail(data.error);return}
      if(data.profile){
        setProfile(data.profile);
        closeImport();
        $("status").textContent="Six strings measured. Press O to open a take or save a copy to keep this calibration.";
        return;
      }
      if(!data.result){
        $("fileStage").textContent=data.label+" · "+Math.round(100*data.value)+"%";
        $("progress").value=data.value;
        return;
      }
      try{
        const result=data.result;
        if(practice.open){
          compareRecording(file,result);
          closeImport();
          return;
        }
        result.title=file.name.replace(/\.[^.]+$/,"")||"Guitar take";
        result.source="Local recording";
        if(studioModel.profile)result.source+=" · Calibrated";
        else if(studioModel.stringProfiles)result.source+=" · Estimated strings";
        result.midi=expressiveMidi(result);
        result.audio=await audioData(file);
        if(id!==importId)return;
        if(library)library.add(result);
        else loadRecording(result);
        closeImport();
        $("status").textContent=notes.length+" notes detected. Press Space to listen.";
      }catch(error){fail(error.message)}
    };
    worker.postMessage({samples,rate,model:studioModel,calibrate:calibrating,
      lead:$("leadMode").checked,pairs:$("pairsMode").checked},[samples.buffer]);
  }catch(error){fail(error.message)}
}

function closeImport(){
  closeRecorder();
  cancelImport();
  importer.close();
  const target=returnFocus?.isConnected&&!returnFocus.closest("[hidden]")?returnFocus:$("open");
  target.focus({preventScroll:true});
}
function backOrClose(){
  if(takeFile&&$("recorder").hidden){
    cancelImport();
    reviewTake();
  }else closeImport();
}
importer.oncancel=event=>{
  if(event.target===importer){event.preventDefault();backOrClose()}
};
$("pick").onclick=()=>picker.click();
picker.onchange=()=>requestImport(picker.files[0]);
$("saveFirst").onclick=saveCopy;
$("replace").onclick=startImport;
$("clearGuitar").onclick=()=>{
  setProfile(null);
  closeImport();
  $("status").textContent="Calibration cleared for future imports.";
};
$("cancelFile").onclick=backOrClose;
window.addEventListener("dragover",event=>{
  if(!event.dataTransfer.types.includes("Files"))return;
  event.preventDefault();
  document.body.classList.add("dragging");
});
window.addEventListener("dragleave",event=>{
  if(!event.relatedTarget)document.body.classList.remove("dragging");
});
window.addEventListener("drop",event=>{
  event.preventDefault();
  document.body.classList.remove("dragging");
  const file=event.dataTransfer.files[0];
  if(!file||importer.open&&(!$("progress").hidden||!$("recorder").hidden))return;
  if(importer.open)requestImport(file);
  else openRecording(file);
});
