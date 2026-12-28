import type {Loss} from '../types'
export function lossValue(pred:number,y:number,loss:Loss,logit?:number){
 if(loss==='bce'){if(logit!==undefined)return Math.max(logit,0)-logit*y+Math.log1p(Math.exp(-Math.abs(logit)));const p=Math.max(1e-15,Math.min(1-1e-15,pred));return -y*Math.log(p)-(1-y)*Math.log1p(-p)}
 return (loss==='halfMse'?.5:1)*(pred-y)**2
}
export function lossDerivative(pred:number,y:number,loss:Loss){if(loss==='bce'){const p=Math.max(1e-15,Math.min(1-1e-15,pred));return (p-y)/(p*(1-p))}return (loss==='halfMse'?1:2)*(pred-y)}
export const categoricalCrossEntropy=(p:number[],target:number[])=>-target.reduce((s,y,i)=>s+y*Math.log(Math.max(1e-15,p[i])),0)
