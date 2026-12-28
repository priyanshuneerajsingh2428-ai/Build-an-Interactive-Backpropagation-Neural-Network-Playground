import type {Activation,Network} from '../types'
export function seededRandom(seed:number){let s=seed>>>0;return()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296}}
export function initialize(inputs:number,hidden:number[],activation:Activation,seed:number):Network {
 if(inputs<1||hidden.some(x=>x<1)||hidden.length<1)throw Error('Invalid architecture')
 const rand=seededRandom(seed),sizes=[inputs,...hidden,1]
 return {inputSize:inputs,layers:sizes.slice(1).map((size,i)=>{const act=i===sizes.length-2?'sigmoid':activation;const fanIn=sizes[i],bound=act==='relu'||act==='leakyRelu'?Math.sqrt(6/fanIn):Math.sqrt(6/(fanIn+size));return {activation:act,weights:Array.from({length:size},()=>Array.from({length:fanIn},()=>bound*(2*rand()-1))),biases:Array(size).fill(0)}})}
}
export const cloneNetwork=(n:Network):Network=>({inputSize:n.inputSize,layers:n.layers.map(l=>({activation:l.activation,weights:l.weights.map(r=>[...r]),biases:[...l.biases]}))})
export const parameterCount=(n:Network)=>n.layers.reduce((s,l)=>s+l.biases.length+l.weights.reduce((a,r)=>a+r.length,0),0)
