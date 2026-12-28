import {useEffect,useRef} from 'react'
import {useSimulation} from '../store/simulationStore'
import {predict} from '../engine/forwardPropagation'
export default function DecisionBoundary(){const ref=useRef<HTMLCanvasElement>(null),{network,data}=useSimulation()
 useEffect(()=>{const el=ref.current!,ctx=el.getContext('2d')!;const draw=()=>{const w=el.clientWidth,h=el.clientHeight,dpr=Math.min(2,devicePixelRatio||1);el.width=w*dpr;el.height=h*dpr;ctx.scale(dpr,dpr);const muted=getComputedStyle(el).getPropertyValue('--muted').trim();ctx.font='11px system-ui';ctx.fillStyle=muted;ctx.textAlign='center';if(network.inputSize!==2){ctx.fillText('2D view requires exactly two input features.',w/2,h/2);return}
 const pad=28,xs=data.map(d=>d.x[0]),ys=data.map(d=>d.x[1]),minX=Math.min(-.2,...xs)-.15,maxX=Math.max(1.2,...xs)+.15,minY=Math.min(-.2,...ys)-.15,maxY=Math.max(1.2,...ys)+.15;const X=(v:number)=>pad+(v-minX)/(maxX-minX)*(w-2*pad),Y=(v:number)=>h-pad-(v-minY)/(maxY-minY)*(h-2*pad);const step=6
 for(let x=pad;x<w-pad;x+=step)for(let y=pad;y<h-pad;y+=step){const a=minX+(x-pad)/(w-2*pad)*(maxX-minX),b=minY+(h-pad-y)/(h-2*pad)*(maxY-minY),p=predict(network,[a,b]);ctx.fillStyle=p>=.5?`rgba(251,146,60,${.10+Math.abs(p-.5)*.66})`:`rgba(56,189,248,${.10+Math.abs(p-.5)*.66})`;ctx.fillRect(x,y,step,step)}
 ctx.strokeStyle='#94a3b833';ctx.strokeRect(pad,pad,w-2*pad,h-2*pad);for(let i=0;i<=4;i++){const x=pad+(w-2*pad)*i/4,y=pad+(h-2*pad)*i/4;ctx.beginPath();ctx.moveTo(x,pad);ctx.lineTo(x,h-pad);ctx.stroke();ctx.beginPath();ctx.moveTo(pad,y);ctx.lineTo(w-pad,y);ctx.stroke()}
 for(const s of data){const correct=(predict(network,s.x)>=.5?1:0)===s.y;ctx.beginPath();ctx.arc(X(s.x[0]),Y(s.x[1]),data.length>10?3.5:9,0,Math.PI*2);ctx.fillStyle=s.y?'#fb923c':'#38bdf8';ctx.fill();ctx.strokeStyle=correct?'#34d399':'#fb7185';ctx.lineWidth=data.length>10?1.5:2.5;ctx.stroke()}
 ctx.fillStyle=muted;ctx.fillText('x₁',w/2,h-5);ctx.fillText('x₂',13,18)
 };draw();const observer=new ResizeObserver(draw);observer.observe(el);return()=>observer.disconnect()},[network,data])
 return <canvas className="boundary-canvas" ref={ref} role="img" aria-label="Model prediction heatmap with labeled training samples"/>
}
