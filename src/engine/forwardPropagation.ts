import type {Network,LayerTrace} from './types'
import {matVec} from './core/matrix'
import {activate,derivative} from './core/activations'
export function forward(n:Network,x:number[]){
 if(x.length!==n.inputSize)throw Error('Input dimensions mismatch')
 let a=x;const layers:LayerTrace[]=n.layers.map((l,layerId)=>{const inputs=a;const weightedSums=matVec(l.weights,inputs).map((v,i)=>v+l.biases[i]);a=weightedSums.map(z=>activate(z,l.activation));return {layerId,inputs:[...inputs],weights:l.weights.map(r=>[...r]),biases:[...l.biases],weightedSums,activations:a,activationDerivatives:weightedSums.map(z=>derivative(z,l.activation)),errorSignals:[],weightGradients:[],biasGradients:[],inputGradients:[],updatedWeights:[],updatedBiases:[]}})
 return {layers,prediction:a[0]}
}
export function predict(n:Network,x:number[]){let a=x;for(const l of n.layers)a=l.weights.map((r,j)=>activate(r.reduce((s,w,i)=>s+w*a[i],l.biases[j]),l.activation));return a[0]}
