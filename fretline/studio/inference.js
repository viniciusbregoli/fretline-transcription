"use strict";

const sampleRate=16000,hop=320,lowNote=40;
const array=(n,f)=>Array.from({length:n},(_,i)=>f(i));
const limit=(x,a,b)=>Math.max(a,Math.min(b,x));

function fourier(size){
  const real=new Float64Array(size),imag=new Float64Array(size);
  const cosine=new Float64Array(size/2),sine=new Float64Array(size/2);
  const reverse=new Uint32Array(size);
  for(let i=0;i<size/2;i++){
    cosine[i]=Math.cos(2*Math.PI*i/size);
    sine[i]=-Math.sin(2*Math.PI*i/size);
  }
  for(let i=1;i<size;i++)reverse[i]=(reverse[i>>1]>>1)|((i&1)?size>>1:0);
  function transform(){
    for(let half=1;half<size;half*=2){
      const step=size/(2*half);
      for(let start=0;start<size;start+=2*half){
        for(let i=start,k=0;i<start+half;i++,k+=step){
          const j=i+half;
          const a=real[j]*cosine[k]-imag[j]*sine[k];
          const b=real[j]*sine[k]+imag[j]*cosine[k];
          real[j]=real[i]-a;imag[j]=imag[i]-b;
          real[i]+=a;imag[i]+=b;
        }
      }
    }
  }
  function forward(input){
    real.fill(0);imag.fill(0);
    for(let i=0;i<input.length;i++)real[reverse[i]]=input[i];
    transform();
  }
  const mag=new Float32Array(size/2+1);
  function magnitude(input){
    forward(input);
    for(let i=0;i<mag.length;i++)mag[i]=Math.sqrt(real[i]*real[i]+imag[i]*imag[i]);
    return mag;
  }
  return {forward,real,imag,magnitude};
}

function hann(n,scale=1){
  return Float32Array.from(array(n,i=>scale*(.5-.5*Math.cos(2*Math.PI*i/(n-1)))));
}

function spectrum(samples,model){
  const {frequencies}=model, width=frequencies.length;
  const frames=Math.floor(samples.length/hop)+1;
  let energy=0;
  for(const x of samples)energy+=x*x;
  const gain=1/Math.max(1e-5,Math.sqrt(energy/samples.length));
  const features=new Float32Array(frames*2*width);
  for(const [channel,size,bins] of [[0,2048,4096],[1,640,1024]]){
    const taper=hann(size,400/size),window=new Float32Array(size),fft=fourier(bins);
    const positions=frequencies.map(hz=>Math.min(bins/2,hz*bins/sampleRate));
    for(let t=0;t<frames;t++){
      const start=t*hop-size/2;
      for(let i=0;i<size;i++)window[i]=(samples[start+i]??0)*gain*taper[i];
      const mag=fft.magnitude(window);
      mag[bins/2]=0;
      const offset=(2*t+channel)*width;
      for(let i=0;i<width;i++){
        const index=positions[i],left=Math.floor(index),fraction=index-left;
        const amplitude=mag[left]*(1-fraction)+mag[Math.min(left+1,bins/2)]*fraction;
        features[offset+i]=Math.log1p(amplitude);
      }
    }
  }
  return features;
}

function unpack(model){
  // Pack eight output channels together so a multiply reuses each input value.
  return model.layers.map(layer=>{
    const {size,channels,width,bias,weights}=layer;
    const raw=new Float32Array(Uint8Array.from(atob(weights),c=>c.charCodeAt(0)).buffer);
    const values=new Float32Array(raw.length);
    const rows=raw.length/width;
    for(let j=0;j<width;j+=8){
      for(let i=0;i<rows;i++){
        for(let k=0;k<8;k++)values[j*rows+i*8+k]=raw[i*width+j+k];
      }
    }
    return {size,channels,width,dilation:layer.dilation,bias:new Float32Array(bias),values,raw};
  });
}

function accelerator(model){
  if(!model.simd||typeof WebAssembly==="undefined")return null;
  try{
    const bytes=Uint8Array.from(atob(model.simd),c=>c.charCodeAt(0));
    return new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
  }catch{
    // Some browsers or local file policies only permit JavaScript.
    return null;
  }
}

function convolve(input,time,pitches,layer,relu,fast){
  const {size,channels,width,dilation,bias,values}=layer;
  const output=new Float32Array(time*pitches*width);
  const padding=size>>1, stride=(pitches+2*padding)*channels;
  let source=input;
  if(padding){
    source=new Float32Array((time+2*dilation)*stride);
    for(let t=0;t<time;t++){
      const first=t*pitches*channels;
      source.set(input.subarray(first,first+pitches*channels),(t+dilation)*stride+channels);
    }
  }
  if(fast&&width%16===0&&relu){
    const memory=new Float32Array(fast.memory.buffer);
    const first=bias.length+layer.raw.length,end=first+source.length;
    if(end+output.length<=memory.length){
      memory.set(bias);memory.set(layer.raw,bias.length);memory.set(source,first);
      fast.convolve(4*first,4*end,time,pitches,channels,size,width,dilation);
      output.set(memory.subarray(end,end+output.length));
      return output;
    }
  }
  let dest=0;
  for(let t=0;t<time;t++)for(let p=0;p<pitches;p++){
    const start=t*stride+p*channels;
    let weight=0;
    for(let out=0;out<width;out+=8){
      let a=bias[out],b=bias[out+1],c=bias[out+2],d=bias[out+3];
      let e=bias[out+4],f=bias[out+5],g=bias[out+6],h=bias[out+7];
      for(let r=0;r<size;r++){
        const from=start+r*stride*dilation,stop=from+size*channels;
        for(let i=from;i<stop;i++,weight+=8){
          const x=source[i];
          if(x===0)continue;
          a+=x*values[weight]; b+=x*values[weight+1];
          c+=x*values[weight+2]; d+=x*values[weight+3];
          e+=x*values[weight+4]; f+=x*values[weight+5];
          g+=x*values[weight+6]; h+=x*values[weight+7];
        }
      }
      output[dest++]=relu?Math.max(0,a):a;output[dest++]=relu?Math.max(0,b):b;
      output[dest++]=relu?Math.max(0,c):c;output[dest++]=relu?Math.max(0,d):d;
      output[dest++]=relu?Math.max(0,e):e;output[dest++]=relu?Math.max(0,f):f;
      output[dest++]=relu?Math.max(0,g):g;output[dest++]=relu?Math.max(0,h):h;
    }
  }
  return output;
}

function predict(features,model,progress){
  if(!model.second)return predictOne(features,model,progress);
  const first=predictOne(features,model,f=>progress(f/2));
  const second=predictOne(features,{...model,...model.second},f=>progress((1+f)/2));
  for(let i=0;i<first.length;i++)first[i]=(first[i]+second[i])*.5;
  return first;
}

function predictOne(features,model,progress){
  const width=2*model.frequencies.length,frames=features.length/width;
  const fast=accelerator(model),layers=unpack(model),pitches=model.position.length;
  const partials=new Uint16Array(model.harmonics),count=partials.length/pitches;
  const context=layers.reduce((n,l)=>n+l.dilation,0);
  const output=new Float32Array(frames*pitches*8);
  for(let start=0;start<frames;start+=128){
    const stop=Math.min(start+128,frames),left=Math.max(0,start-context);
    const time=Math.min(stop+context,frames)-left;
    let x=new Float32Array(time*pitches*(count+1)),cursor=0;
    for(let i=left;i<left+time;i++)for(let p=0;p<pitches;p++){
      for(let j=0;j<count;j++)x[cursor++]=features[i*width+partials[p*count+j]]/3;
      x[cursor++]=model.position[p];
    }
    for(let i=0;i<layers.length;i++)x=convolve(x,time,pitches,layers[i],i<layers.length-1,fast);
    output.set(x.subarray((start-left)*pitches*8,(stop-left)*pitches*8),start*pitches*8);
    progress(stop/frames);
  }
  return output;
}
