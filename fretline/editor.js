const openStrings=[64,59,55,50,45,40];
const positionsOnNeck=[];
const initialStrings=notes.map(n=>n.string);
const undoStack=[],redoStack=[];
let editing=false, shown=-1;

function alternatives(midi){
  return openStrings.map((pitch,i)=>({string:i+1,fret:midi-pitch}))
    .filter(pos=>pos.fret>=0&&pos.fret<=22);
}

function updateEdits(){
  const count=notes.filter((n,i)=>n.string!==initialStrings[i]).length;
  $("changes").textContent=count?count+(count===1?" edit":" edits"):"";
  $("undo").disabled=!undoStack.length;
  $("redo").disabled=!redoStack.length;
  if(song.reference){
    $("jump").disabled=notes.every((n,i)=>song.reference[i]?.string===n.string);
  }
}

function setEditing(open){
  editing=open;
  $("positions").hidden=!open;
  $("neck").classList.toggle("editing",open);
  $("edit").setAttribute("aria-pressed",open);
  $("edit").firstChild.textContent=open?"Done ":"Edit string ";
  if(open){
    audio.pause();
    if(current(audio.currentTime)<0)seek(notes[0].t);
  }
  draw();
  if(open){
    $("strings").querySelector('[aria-pressed="true"]')?.focus();
    $("neck").scrollIntoView({block:"nearest"});
  }else $("edit").focus({preventScroll:true});
}

function showPositions(index){
  const note=notes[index];
  if(shown!==index){
    const hadFocus=$("strings").contains(document.activeElement);
    shown=index;
    $("strings").replaceChildren();
    $("choose").textContent=note?"Play "+nameOf(note.midi)+" on":"Choose a note first";
    if(!note)return;
    for(const pos of alternatives(note.midi)){
      const button=document.createElement("button");
      button.dataset.string=pos.string;
      button.textContent=pos.string+" · "+tuning[pos.string-1]+" / fret "+pos.fret;
      button.setAttribute("aria-label","String "+pos.string+", fret "+pos.fret);
      if(song.reference?.[index]?.string===pos.string){
        button.classList.add("reference");
        button.title="GuitarSet position";
      }
      button.onclick=()=>chooseString(pos.string);
      $("strings").append(button);
      if(hadFocus&&note.string===pos.string)button.focus({preventScroll:true});
    }
  }
  for(const button of $("strings").children){
    button.setAttribute("aria-pressed",Number(button.dataset.string)===note.string);
  }
}

function applyPosition(index,string){
  const note=notes[index];
  note.string=string;
  note.fret=note.midi-openStrings[string-1];
  updateEdits();
  draw();
  if(editing)$("strings").querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
}

function chooseString(string){
  const index=current(audio.currentTime),note=notes[index];
  if(!note||note.string===string)return;
  if(!alternatives(note.midi).some(pos=>pos.string===string)){
    $("status").textContent=nameOf(note.midi)+" is out of range on string "+string+".";
    return;
  }
  $("status").textContent="";
  undoStack.push({index,before:note.string,after:string});
  redoStack.length=0;
  applyPosition(index,string);
}

function moveHistory(forward){
  const edit=(forward?redoStack:undoStack).pop();
  if(!edit)return;
  (forward?undoStack:redoStack).push(edit);
  audio.pause();
  seek(notes[edit.index].t);
  applyPosition(edit.index,forward?edit.after:edit.before);
}

$("neck").onclick=e=>{
  if(!editing)return;
  const box=$("neck").getBoundingClientRect();
  const x=e.clientX-box.left,y=e.clientY-box.top;
  const hit=positionsOnNeck.find(p=>Math.hypot(p.u-x,p.v-y)<=14);
  if(hit)chooseString(hit.string);
};

function saveCopy(){
  // The copy should start paused with empty history, whatever the live controls show.
  const data=shell.querySelector("#recording");
  data.textContent="const song="+JSON.stringify(song).replaceAll("<","\\u003c")+";";
  const blob=new Blob(["<!doctype html>\n",shell.outerHTML],{type:"text/html"});
  data.textContent="";
  const url=URL.createObjectURL(blob);
  download("html",url);
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}
