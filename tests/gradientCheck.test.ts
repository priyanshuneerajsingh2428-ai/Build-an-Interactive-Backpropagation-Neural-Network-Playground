import {describe,it,expect} from 'vitest'
import {initialize,cloneNetwork} from '../src/engine/core/initialization'
import {gradients} from '../src/engine/backpropagation'
import {forward} from '../src/engine/forwardPropagation'
import {lossValue} from '../src/engine/core/losses'
import type {Activation,Loss} from '../src/engine/types'
describe('central finite differences',()=>{for(const act of ['sigmoid','tanh','relu','leakyRelu','linear'] as Activation[])for(const loss of ['bce','mse','halfMse'] as Loss[])it(act+' '+loss+' every parameter',()=>{const n=initialize(2,[3,2],act,42);n.layers.forEach(l=>l.biases=l.biases.map((_,i)=>.21+.13*i));const sample={x:[.4,-.7],y:1 as const},r=gradients(n,sample,loss),eps=1e-5
 const L=(m:typeof n)=>{const f=forward(m,sample.x);return lossValue(f.prediction,sample.y,loss,f.layers.at(-1)!.weightedSums[0])}
 n.layers.forEach((l,i)=>{l.weights.forEach((row,j)=>row.forEach((_,k)=>{const p=cloneNetwork(n),m=cloneNetwork(n);p.layers[i].weights[j][k]+=eps;m.layers[i].weights[j][k]-=eps;expect(Math.abs((L(p)-L(m))/(2*eps)-r.gradients[i].weights[j][k])).toBeLessThan(1e-6)}));l.biases.forEach((_,j)=>{const p=cloneNetwork(n),m=cloneNetwork(n);p.layers[i].biases[j]+=eps;m.layers[i].biases[j]-=eps;expect(Math.abs((L(p)-L(m))/(2*eps)-r.gradients[i].biases[j])).toBeLessThan(1e-6)})})})})
