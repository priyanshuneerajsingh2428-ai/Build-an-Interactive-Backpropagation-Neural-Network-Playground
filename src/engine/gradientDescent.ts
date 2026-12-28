import type {Network,Gradients} from './types'
export function applyGradients(n:Network,g:Gradients[],rate:number):Network{
 return {inputSize:n.inputSize,layers:n.layers.map((l,i)=>({...l,weights:l.weights.map((r,j)=>r.map((w,k)=>w-rate*g[i].weights[j][k])),biases:l.biases.map((b,j)=>b-rate*g[i].biases[j])}))}
}
export function averageGradients(all:Gradients[][]):Gradients[]{if(!all.length)throw Error('Empty batch');return all[0].map((l,i)=>({weights:l.weights.map((r,j)=>r.map((_,k)=>all.reduce((s,g)=>s+g[i].weights[j][k],0)/all.length)),biases:l.biases.map((_,j)=>all.reduce((s,g)=>s+g[i].biases[j],0)/all.length)}))}
