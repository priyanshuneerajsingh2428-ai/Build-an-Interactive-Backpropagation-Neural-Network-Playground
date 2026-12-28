import {create} from 'zustand'
import {cloneNetwork,initialize} from '../engine/core/initialization'
import {traceSample} from '../engine/backpropagation'
import {evaluate,trainEpoch} from '../engine/training'
import type {Activation,Loss,Network,Sample,Trace,Epoch} from '../engine/types'
import {loadData,workedNetwork,workedSample,type Dataset} from '../datasets'
export type Mode='steps'|'pass'|'training'
export type StepKind='input'|'multiply'|'sum'|'bias'|'activate'|'pass'|'prediction'|'loss'|'delta'|'weightGradient'|'biasGradient'|'propagate'|'update'|'result'
export type Operation={kind:StepKind;layer:number;neuron:number}
export function operations(t:Trace):Operation[]{const steps:Operation[]=[{kind:'input',layer:0,neuron:0}]
 t.layers.forEach((l,i)=>{l.activations.forEach((_,j)=>{for(const kind of ['multiply','sum','bias','activate'] as StepKind[])steps.push({kind,layer:i,neuron:j})});steps.push({kind:'pass',layer:i,neuron:0})})
 const out=t.layers.length-1;steps.push({kind:'prediction',layer:out,neuron:0},{kind:'loss',layer:out,neuron:0})
 for(let i=out;i>=0;i--){t.layers[i].activations.forEach((_,j)=>{for(const kind of ['delta','weightGradient','biasGradient'] as StepKind[])steps.push({kind,layer:i,neuron:j})});steps.push({kind:'propagate',layer:i,neuron:0})}
 t.layers.forEach((l,i)=>l.activations.forEach((_,j)=>steps.push({kind:'update',layer:i,neuron:j})));steps.push({kind:'result',layer:out,neuron:0});return steps
}
type State={datasetName:Dataset;data:Sample[];initial:Network;network:Network;hidden:number[];activation:Activation;loss:Loss;rate:number;seed:number;batchSize:number;maxEpochs:number;targetLoss:number;speed:number;mode:Mode;playing:boolean;history:Epoch[];epoch:number;sampleIndex:number;trace:Trace|null;steps:Operation[];phase:number;replay:boolean;status:'ready'|'training'|'converged'|'limit'|'unstable';totalDuration:number;gradientNorm:number;layerNorms:number[]}
type Actions={configure:(opts:Partial<Pick<State,'hidden'|'activation'|'loss'|'rate'|'seed'|'batchSize'|'maxEpochs'|'targetLoss'>>)=>void;selectData:(n:Dataset)=>void;setData:(data:Sample[])=>void;editInitial:(network:Network)=>void;randomize:()=>void;loadExample:()=>void;reset:()=>void;setMode:(m:Mode)=>void;setSpeed:(v:number)=>void;setPlaying:(v:boolean)=>void;advance:()=>void;nextSample:()=>void;nextEpoch:()=>void;replayLast:()=>void}
const initial=initialize(2,[4,4],'tanh',42)
function fresh(network:Network):Partial<State>{return {network:cloneNetwork(network),playing:false,history:[],epoch:0,sampleIndex:0,trace:null,steps:[],phase:-1,replay:false,status:'ready',totalDuration:0,gradientNorm:0,layerNorms:[]}}
const done=(s:State)=>['converged','limit','unstable'].includes(s.status)
function statusFor(s:State,network:Network,epoch:number){const e=evaluate(network,s.data,s.loss);if(!Number.isFinite(e.loss)||network.layers.some(l=>l.weights.flat().some(w=>!Number.isFinite(w))||l.biases.some(b=>!Number.isFinite(b))))return 'unstable' as const;if(e.loss<=s.targetLoss&&e.accuracy===100)return 'converged' as const;if(epoch>=s.maxEpochs)return 'limit' as const;return 'training' as const}
export const useSimulation=create<State&Actions>((set,get)=>({
 datasetName:'XOR',data:loadData('XOR'),initial,network:cloneNetwork(initial),hidden:[4,4],activation:'tanh',loss:'bce',rate:.4,seed:42,batchSize:4,maxEpochs:1000,targetLoss:.08,speed:1,mode:'steps',playing:false,history:[],epoch:0,sampleIndex:0,trace:null,steps:[],phase:-1,replay:false,status:'ready',totalDuration:0,gradientNorm:0,layerNorms:[],
 configure:opts=>set(s=>{const rebuild=opts.hidden!==undefined||opts.activation!==undefined||opts.seed!==undefined;const hidden=opts.hidden??s.hidden,activation=opts.activation??s.activation,seed=opts.seed??s.seed;const n=rebuild?initialize(s.data[0].x.length,hidden,activation,seed):s.initial;const data=opts.seed!==undefined&&s.datasetName!=='Custom'?loadData(s.datasetName,seed):s.data;return {...opts,data,initial:n,...fresh(n)}}),
 selectData:datasetName=>set(s=>{const data=loadData(datasetName,s.seed);const n=initialize(data[0].x.length,s.hidden,s.activation,s.seed);return {datasetName,data,initial:n,...fresh(n)}}),
 setData:data=>set(s=>{if(!data.length)return s;const n=data[0].x.length===s.initial.inputSize?s.initial:initialize(data[0].x.length,s.hidden,s.activation,s.seed);return {datasetName:'Custom',data,initial:n,...fresh(n)}}),
 editInitial:network=>set({initial:cloneNetwork(network),...fresh(network)}),randomize:()=>get().configure({seed:Math.floor(Math.random()*1e9)}),
 loadExample:()=>set({datasetName:'Custom',data:[workedSample],hidden:[2],activation:'sigmoid',loss:'halfMse',rate:.5,batchSize:1,initial:cloneNetwork(workedNetwork),mode:'steps',...fresh(workedNetwork)}),
 reset:()=>set(fresh(get().initial)),setMode:mode=>set({mode,playing:false}),setSpeed:speed=>set({speed}),setPlaying:playing=>set(s=>({playing:playing&&(!done(s)||s.replay)})),
 advance:()=>{const s=get();if(done(s)&&!s.replay)return
 if(!s.trace||s.phase<0||s.phase===s.steps.length-1){if(s.replay){set({replay:false,playing:false});return}const trace=traceSample(s.network,s.data[s.sampleIndex],s.loss,s.rate);set({trace,steps:operations(trace),phase:0,status:'training'});return}
 const phase=s.phase+1
 if(phase!==s.steps.length-1){set({phase});return}
 if(s.replay){set({phase,playing:false});return}
 const network=s.trace.networkAfter,layerNorms=s.trace.layers.map(l=>Math.hypot(...l.weightGradients.flat(),...l.biasGradients)),gradientNorm=Math.hypot(...layerNorms),ended=s.sampleIndex===s.data.length-1,epoch=s.epoch+Number(ended),e=evaluate(network,s.data,s.loss),status=ended?statusFor(s,network,epoch):'training'
 const history=ended?[...s.history,{epoch,loss:e.loss,accuracy:e.accuracy,gradientNorm,layerNorms,duration:0}]:s.history
 set({phase,network,sampleIndex:ended?0:s.sampleIndex+1,epoch,status,gradientNorm,layerNorms,history,playing:status==='training'&&s.playing})
 },
 nextSample:()=>{let s=get();if(done(s)&&!s.replay)return;if(s.replay){set({replay:false,trace:null,phase:-1,steps:[]});s=get()}if(s.phase===-1||s.phase===s.steps.length-1)get().advance();const size=get().steps.length;for(let i=0;i<size&&get().phase<size-1;i++)get().advance()},
 nextEpoch:()=>{const s=get();if(done(s))return;const r=trainEpoch(s.network,s.data,s.loss,s.rate,s.batchSize,s.epoch+1),status=statusFor(s,r.network,r.record.epoch);set({network:r.network,epoch:r.record.epoch,history:[...s.history,r.record],trace:r.trace,steps:operations(r.trace),phase:-1,replay:false,sampleIndex:0,status,totalDuration:s.totalDuration+r.record.duration,gradientNorm:r.record.gradientNorm,layerNorms:r.record.layerNorms,playing:status==='training'&&s.playing})},
 replayLast:()=>set(s=>s.trace?{replay:true,mode:'pass',phase:0,steps:operations(s.trace),playing:false}:s)
}))
