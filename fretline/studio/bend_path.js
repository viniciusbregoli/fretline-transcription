// The pitch grid and phase estimates follow bend_path.py at 100 frames per second.
const bendPath=(()=>{
  const grid=array(90,i=>(i-13)/20),bins=4096;
  const hz=m=>440*2**((m-69)/12);
  function spectrum(samples,start,stop){
    const fft=fourier(bins),window=new Float32Array(1280),taper=hann(1280);
    const peak=new Float64Array(stop-start),mag=[];
    for(let t=start;t<stop;t++){
      for(let i=0;i<1280;i++)window[i]=(samples[t*160+i-640]??0)*taper[i];
      const row=fft.magnitude(window).slice();
      let top=0;
      for(const value of row)top=Math.max(top,value);
      peak[t-start]=top;
      for(let i=0;i<row.length;i++)row[i]/=Math.max(1e-8,top);
      mag.push(row);
    }
    return {mag,peak};
  }
  function independent(row,midi,other){
    const fundamental=hz(midi)*bins/sampleRate,neighbor=hz(other)*bins/sampleRate;
    let best=0;
    for(let h=1;h<=6;h++){
      const k=h*fundamental;
      if(k<bins/2-2&&Math.abs(k-Math.max(1,Math.round(k/neighbor))*neighbor)>=5){
        best=Math.max(best,row[Math.round(k)]);
      }
    }
    return best;
  }
  function ridge(mag,midi,companion){
    const centers=grid.map(d=>hz(midi+d)*bins/sampleRate);
    const discount=grid.map(d=>1-.36*limit((.85-Math.abs(midi+d-companion))/.25,0,1));
    const penalty=grid.map(d=>.013*Math.min(1,(d/.65)**2));
    const previous=grid.map(d=>-3*Math.max(0,Math.abs(d)-.3)),next=new Float64Array(grid.length);
    const power=[],back=[];
    for(const spectrum of mag){
      const row=new Float64Array(grid.length),choice=new Uint8Array(grid.length);
      for(let j=0;j<grid.length;j++){
        for(let h=1;h<=6;h++){
          const k=h*centers[j],i=Math.floor(k);
          if(i<bins/2)row[j]+=(spectrum[i]+(k-i)*(spectrum[i+1]-spectrum[i]))/6;
        }
        let best=-Infinity;
        for(let delta=-4;delta<=4;delta++){
          const from=limit(j+delta,0,grid.length-1);
          const score=previous[from]-.017*(delta/2)**2;
          if(score>best){best=score;choice[j]=from}
        }
        next[j]=best+row[j]*discount[j]-penalty[j];
      }
      for(let j=0;j<grid.length;j++)previous[j]=next[j];
      power.push(row);back.push(choice);
    }
    const path=new Float64Array(mag.length),strength=[],fixed=[];
    let j=previous.indexOf(Math.max(...previous));
    for(let t=mag.length-1;t>=0;t--){
      const row=power[t],mid=row[j],left=row[Math.max(0,j-1)],right=row[Math.min(grid.length-1,j+1)];
      const shift=.5*(right-left)/Math.max(1e-7,2*mid-left-right);
      path[t]=midi+grid[j]+limit(shift,-.5,.5)/20;
      strength[t]=mid;
      fixed[t]=Math.max(...row.subarray(10,17));
      j=back[t][j];
    }
    return {path,strength,fixed};
  }
  function phase(hz,n){
    const angles=new Float64Array(n);
    let total=0;
    for(let i=0;i<n;i++){
      const j=Math.floor(i/160),f=hz[j];
      total+=f+((hz[j+1]??f)-f)*(i%160)/160;
      angles[i]=-2*Math.PI/sampleRate*total;
    }
    return angles;
  }
  function average(x,width,count,buffer){
    // Integrate twice with a rectangular window to obtain the triangular taper.
    const radius=width/2,n=x.length;
    for(let i=0;i<n;i++)buffer[i+1]=buffer[i]+x[i];
    for(let i=0;i<n;i++)x[i]=buffer[Math.min(n,i+radius)]-buffer[Math.max(0,i-radius)];
    for(let i=0;i<n;i++)buffer[i+1]=buffer[i]+x[i];
    return Float64Array.from({length:count},(_,t)=>
      (buffer[Math.min(n,t*160+radius)]-buffer[Math.max(0,t*160-radius)])/(width*width));
  }
  function refine(samples,path,other,width=560){
    const n=samples.length,count=path.length;
    const ref=typeof other==="number"?new Float64Array(count).fill(hz(other)):other.map(hz);
    const ratio=quantile(path.map(hz),.5)/quantile(ref,.5),neighbor=phase(ref,n);
    const buffers=array(6,()=>new Float64Array(n)),temp=new Float64Array(n+1);
    const [x,y,u,v,re,im]=buffers;
    for(let pass=0;pass<2;pass++){
      const freq=path.map(hz),carrier=phase(freq,n);
      const error=new Float64Array(count),weight=new Float64Array(count);
      for(let h=1;h<=4;h++){
        const g=Math.max(1,Math.round(h*ratio));
        for(let i=0;i<n;i++){
          const a=Math.cos(h*carrier[i]),b=Math.sin(h*carrier[i]);
          const c=Math.cos(g*neighbor[i]),d=Math.sin(g*neighbor[i]);
          x[i]=samples[i]*a;y[i]=samples[i]*b;
          u[i]=samples[i]*c;v[i]=samples[i]*d;
          re[i]=a*c+b*d;im[i]=b*c-a*d;
        }
        const [a,b,c,d,r,s]=buffers.map(values=>average(values,width,count,temp));
        // Fit both amplitudes together. A mono signal cannot distinguish two
        // equal frequencies, so limit the correction as the strings meet.
        const confidence=new Float64Array(count),delta=new Float64Array(count);
        for(let t=0;t<count;t++){
          const separation=1.04-r[t]*r[t]-s[t]*s[t];
          a[t]=(a[t]-(r[t]*c[t]-s[t]*d[t])/1.04)/separation;
          b[t]=(b[t]-(r[t]*d[t]+s[t]*c[t])/1.04)/separation;
          confidence[t]=Math.hypot(a[t],b[t])*Math.sqrt(h)*separation;
          if(t)delta[t]=Math.atan2(b[t]*a[t-1]-a[t]*b[t-1],a[t]*a[t-1]+b[t]*b[t-1])*100/(2*Math.PI*h);
        }
        delta[0]=delta[1];
        for(let t=0;t<count;t++){
          const difference=12*Math.log2(Math.max(.1,1+(delta[t]+(delta[t+1]??delta[t]))/(2*freq[t])));
          const w=confidence[t]*Math.exp(-.5*(difference/.18)**2);
          error[t]+=difference*w;weight[t]+=w;
        }
      }
      for(let t=0;t<count;t++)path[t]+=error[t]/Math.max(1e-9,weight[t]);
    }
    return path;
  }
  return {spectrum,independent,ridge,refine};
})();
