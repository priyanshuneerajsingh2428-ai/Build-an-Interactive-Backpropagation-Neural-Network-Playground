import type {Network,Sample,Loss,Gradients,Trace} from './types'
import {forward,predict} from './forwardPropagation'
import {lossValue,lossDerivative} from './core/losses'
import {outer,transposedMatVec} from './core/matrix'
import {applyGradients} from './gradientDescent'
export function gradients(n:Network,sample:Sample,lossType:Loss){
 const f=forward(n,sample.x),last=f.layers.at(-1)!,loss=lossValue(f.prediction,sample.y,lossType,last.weightedSums[0])
 let upstream:number[]=[]
 for(let i=f.layers.length-1;i>=0;i--){const l=f.layers[i];const delta=i===f.layers.length-1?[lossType==='bce'&&n.layers[i].activation==='sigmoid'?f.prediction-sample.y:lossDerivative(f.prediction,sample.y,lossType)*l.activationDerivatives[0]]:upstream.map((v,j)=>v*l.activationDerivatives[j]);l.errorSignals=delta;l.weightGradients=outer(delta,l.inputs);l.biasGradients=[...delta];l.inputGradients=transposedMatVec(l.weights,delta);upstream=l.inputGradients}
 return {...f,loss,gradients:f.layers.map(l=>({weights:l.weightGradients,biases:l.biasGradients})) as Gradients[]}
}
export function traceSample(n:Network,sample:Sample,lossType:Loss,rate:number):Trace{
 const f=gradients(n,sample,lossType),networkAfter=applyGradients(n,f.gradients,rate)
 for(const l of f.layers){l.updatedWeights=networkAfter.layers[l.layerId].weights;l.updatedBiases=networkAfter.layers[l.layerId].biases}
 const after=forward(networkAfter,sample.x)
 return {layers:f.layers,sample,prediction:f.prediction,loss:f.loss,rate,lossType,networkAfter,newPrediction:predict(networkAfter,sample.x),newLoss:lossValue(after.prediction,sample.y,lossType,after.layers.at(-1)!.weightedSums[0])}
}
