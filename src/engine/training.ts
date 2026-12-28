import type {Network,Sample,Loss,Epoch} from './types'
import {forward} from './forwardPropagation'
import {gradients,traceSample} from './backpropagation'
import {lossValue} from './core/losses'
import {averageGradients,applyGradients} from './gradientDescent'
export function evaluate(n:Network,data:Sample[],lossType:Loss){let loss=0,correct=0;const predictions=data.map(s=>{const f=forward(n,s.x),p=f.prediction;loss+=lossValue(p,s.y,lossType,f.layers.at(-1)!.weightedSums[0]);const predicted=p>=.5?1:0;correct+=Number(predicted===s.y);return {sample:s,probability:p,predicted}});return {loss:loss/Math.max(1,data.length),accuracy:100*correct/Math.max(1,data.length),predictions}}
export function trainBatch(n:Network,data:Sample[],lossType:Loss,rate:number){const all=data.map(s=>gradients(n,s,lossType).gradients),g=averageGradients(all),layerNorms=g.map(l=>Math.hypot(...l.weights.flat(),...l.biases));return {network:applyGradients(n,g,rate),layerNorms,gradientNorm:Math.hypot(...layerNorms),trace:traceSample(n,data[0],lossType,rate)}}
export function trainEpoch(n:Network,data:Sample[],lossType:Loss,rate:number,batchSize:number,epoch:number){const start=performance.now();let network=n;let gradientNorm=0,layerNorms:number[]=[],trace=traceSample(n,data[0],lossType,rate);let batches=0
 for(let i=0;i<data.length;i+=batchSize){const r=trainBatch(network,data.slice(i,i+batchSize),lossType,rate);network=r.network;gradientNorm+=r.gradientNorm;layerNorms=r.layerNorms;trace=r.trace;batches++}
 const e=evaluate(network,data,lossType),record:Epoch={epoch,loss:e.loss,accuracy:e.accuracy,gradientNorm:gradientNorm/batches,layerNorms,duration:performance.now()-start};return {network,record,trace}
}
