import {it,expect} from 'vitest'
import {activate,derivative,softmax,softmaxJacobian} from '../src/engine/core/activations'
import {matVec,outer,transposedMatVec} from '../src/engine/core/matrix'
import {initialize,parameterCount} from '../src/engine/core/initialization'
import {lossValue} from '../src/engine/core/losses'
import {traceSample,gradients} from '../src/engine/backpropagation'
import {averageGradients} from '../src/engine/gradientDescent'
import {trainEpoch,evaluate} from '../src/engine/training'
import {workedNetwork,workedSample,loadData} from '../src/datasets'
it('matrix operations',()=>{expect(matVec([[1,2],[3,4]],[1,2])).toEqual([5,11]);expect(transposedMatVec([[1,2],[3,4]],[1,2])).toEqual([7,10]);expect(outer([2,3],[4,5])).toEqual([[8,10],[12,15]])})
it('stable activation and derivatives',()=>{expect(activate(1000,'sigmoid')).toBe(1);expect(activate(-1000,'sigmoid')).toBe(0);expect(derivative(0,'sigmoid')).toBe(.25);expect(derivative(-2,'relu')).toBe(0);expect(derivative(-2,'leakyRelu')).toBe(.01);expect(softmax([1000,1000])).toEqual([.5,.5]);expect(softmaxJacobian([.5,.5])).toEqual([[.25,-.25],[-.25,.25]])})
it('stable BCE from logits',()=>{expect(lossValue(1,0,'bce',1000)).toBe(1000);expect(lossValue(0,1,'bce',-1000)).toBe(1000)})
it('deterministic initialization and dimensions',()=>{expect(initialize(2,[4,4],'tanh',42)).toEqual(initialize(2,[4,4],'tanh',42));expect(parameterCount(initialize(2,[4,4],'tanh',42))).toBe(37)})
it('worked example performs forward and backward propagation',()=>{const t=traceSample(workedNetwork,workedSample,'halfMse',.5);expect(t.layers[0].weightedSums[0]).toBeCloseTo(.3775);expect(t.layers[0].weightedSums[1]).toBeCloseTo(.3925);expect(t.newLoss).toBeLessThan(t.loss);expect(t.layers[1].weightGradients[0][0]).toBeCloseTo(t.layers[1].errorSignals[0]*t.layers[1].inputs[0]);expect(t.layers[0].updatedWeights[0][0]).toBeCloseTo(.15-.5*t.layers[0].weightGradients[0][0]);expect(workedNetwork.layers[0].weights[0][0]).toBe(.15)})
it('averages gradients across mini batches',()=>{const n=initialize(2,[3],'tanh',2),d=loadData('XOR'),a=gradients(n,d[0],'bce').gradients,b=gradients(n,d[1],'bce').gradients;expect(averageGradients([a,b])[0].weights[0][0]).toBeCloseTo((a[0].weights[0][0]+b[0].weights[0][0])/2)})
it('learns XOR with a deterministic configuration',()=>{let n=initialize(2,[4,4],'tanh',42);const d=loadData('XOR');const init=evaluate(n,d,'bce').loss;for(let i=1;i<=1000;i++)n=trainEpoch(n,d,'bce',.4,4,i).network;const e=evaluate(n,d,'bce');expect(e.accuracy).toBe(100);expect(e.loss).toBeLessThan(.12);expect(e.loss).toBeLessThan(init)})
