import type {Sample,Network} from '../engine/types'
import {seededRandom} from '../engine/core/initialization'
export const names=['XOR','AND','OR','NAND','Two moons','Spiral','Custom'] as const
export type Dataset=typeof names[number]
export function loadData(name:Dataset,seed=42):Sample[]{const rand=seededRandom(seed)
 if(name==='Two moons')return Array.from({length:80},(_,i)=>{const y=(i<40?0:1) as 0|1,t=(i%40)/39*Math.PI,noise=()=>.12*(rand()-.5);return {x:y?[1-Math.cos(t)+noise(),.5-Math.sin(t)+noise()]:[Math.cos(t)+noise(),Math.sin(t)+noise()],y}})
 if(name==='Spiral')return Array.from({length:100},(_,i)=>{const y=(i<50?0:1) as 0|1,r=(i%50)/49+.05,t=2.7*Math.PI*r+y*Math.PI+.25*(rand()-.5);return {x:[r*Math.cos(t),r*Math.sin(t)],y}})
 return [[0,0],[0,1],[1,0],[1,1]].map(x=>({x,y:(name==='AND'?x[0]&x[1]:name==='OR'?x[0]|x[1]:name==='NAND'?1-(x[0]&x[1]):x[0]^x[1]) as 0|1}))
}
export const workedNetwork:Network={inputSize:2,layers:[{activation:'sigmoid',weights:[[.15,.20],[.25,.30]],biases:[.35,.35]},{activation:'sigmoid',weights:[[.40,.45]],biases:[.60]}]}
export const workedSample:Sample={x:[.05,.10],y:1}
