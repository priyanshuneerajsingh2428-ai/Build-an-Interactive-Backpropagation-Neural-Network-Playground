import type {Activation} from '../types'
export const activationNames:Record<Activation,string>={sigmoid:'Sigmoid',tanh:'Tanh',relu:'ReLU',leakyRelu:'Leaky ReLU',linear:'Linear'}
export function activate(z:number,a:Activation){switch(a){case 'sigmoid':return z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z));case 'tanh':return Math.tanh(z);case 'relu':return Math.max(0,z);case 'leakyRelu':return z>=0?z:.01*z;case 'linear':return z}}
export function derivative(z:number,a:Activation){const x=activate(z,a);switch(a){case 'sigmoid':return x*(1-x);case 'tanh':return 1-x*x;case 'relu':return z>0?1:0;case 'leakyRelu':return z>0?1:.01;case 'linear':return 1}}
// Stable softmax primitive for future multiclass extensions; binary UI uses sigmoid.
export function softmax(z:number[]){const max=Math.max(...z),v=z.map(x=>Math.exp(x-max)),s=v.reduce((a,b)=>a+b,0);return v.map(x=>x/s)}
export const softmaxJacobian=(p:number[])=>p.map((v,i)=>p.map((w,j)=>v*((i===j?1:0)-w)))
