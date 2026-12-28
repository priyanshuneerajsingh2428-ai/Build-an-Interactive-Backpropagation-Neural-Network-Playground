export function matVec(m:number[][],v:number[]):number[]{if(m.some(r=>r.length!==v.length))throw Error('Matrix/vector shape mismatch');return m.map(row=>row.reduce((sum,w,i)=>sum+w*v[i],0))}
export function transposedMatVec(m:number[][],v:number[]):number[]{if(m.length!==v.length)throw Error('Transpose/vector shape mismatch');return Array.from({length:m[0].length},(_,j)=>m.reduce((sum,row,i)=>sum+row[j]*v[i],0))}
export const outer=(a:number[],b:number[])=>a.map(v=>b.map(w=>v*w))
export const norm=(a:number[])=>Math.hypot(...a)
