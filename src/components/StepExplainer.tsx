import {useSimulation} from '../store/simulationStore'
import MathView,{fmt} from './Math'
export default function StepExplainer(){const s=useSimulation(),op=s.steps[s.phase],t=s.trace;if(!op||!t)return <div className="empty-explainer"><div className="empty-symbol">∇</div><h3>Follow the chain rule</h3><p>Start a sample to inspect every forward and backward calculation.</p><MathView tex="\\delta^l=(W^{l+1})^T\\delta^{l+1}\\odot f'(z^l)" block/></div>
 const l=t.layers[op.layer],j=op.neuron,vec=(a:number[])=>'['+a.map(fmt).join(', ')+']',w=l.weights[j],x=l.inputs,z=l.weightedSums[j],a=l.activations[j],sum=w.reduce((v,b,k)=>v+b*x[k],0),grad=l.weightGradients[j],delta=l.errorSignals[j]
 const equations:Record<string,[string,string,string,string]>={
 input:['Read inputs','Read the selected training example.','x='+vec(t.sample.x),'y='+t.sample.y],
 multiply:['Weighted contributions','Multiply each input by this neuron’s weight.','w_i x_i',w.map((v,i)=>'('+fmt(v)+')('+fmt(x[i])+')='+fmt(v*x[i])).join('\\\\')],
 sum:['Sum the products','Combine contributions before adding bias.','s=\\sum_i w_i x_i',w.map((v,i)=>'('+fmt(v*x[i])+')').join('+')+'='+fmt(sum)],
 bias:['Add bias','Bias shifts the pre-activation score.','z=s+b',fmt(sum)+'+('+fmt(l.biases[j])+')='+fmt(z)],
 activate:['Apply activation','The activation transforms the weighted sum.','a=f(z)','f('+fmt(z)+')='+fmt(a)],
 pass:['Pass activations','The layer outputs become the inputs of the next layer.','a^l=f(z^l)','a^l='+vec(l.activations)],
 prediction:['Make prediction','The sigmoid output is interpreted as a probability.','\\hat y=a^{L}',fmt(t.prediction)+'\\quad\\text{class }'+(t.prediction>=.5?1:0)],
 loss:['Calculate loss','Compare the prediction with the target. Loss is not classification accuracy.',t.lossType==='bce'?'L=-y\\log(\\hat y)-(1-y)\\log(1-\\hat y)':t.lossType==='mse'?'L=(\\hat y-y)^2':'L=\\frac12(\\hat y-y)^2','L('+fmt(t.prediction)+','+t.sample.y+')='+fmt(t.loss)],
 delta:['Calculate error signal','Use the chain rule to compute the derivative of loss with respect to this neuron’s pre-activation.',op.layer===t.layers.length-1&&t.lossType==='bce'?'\\delta=\\hat y-y':op.layer===t.layers.length-1?'\\delta=\\frac{\\partial L}{\\partial a} f\'(z)':'\\delta^l=((W^{l+1})^T\\delta^{l+1})_j f\'(z_j)','f\'(z)='+fmt(l.activationDerivatives[j])+'\\quad\\delta='+fmt(delta)],
 weightGradient:['Weight gradients','The derivative of each weight is its input multiplied by this neuron’s error signal.','\\frac{\\partial L}{\\partial w_i}=\\delta x_i',grad.map((g,i)=>fmt(delta)+'('+fmt(x[i])+')='+fmt(g)).join('\\\\')],
 biasGradient:['Bias gradient','The bias derivative is the neuron’s error signal.','\\frac{\\partial L}{\\partial b}=\\delta',fmt(delta)],
 propagate:['Propagate backward','The transpose of the original weight matrix sends gradients to the previous layer.','\\frac{\\partial L}{\\partial a^{l-1}}=(W^l)^T\\delta^l',vec(l.inputGradients)],
 update:['Gradient descent','Subtract learning rate times gradient from original parameters. All gradients were computed before any updates.','w_i\'=w_i-\\eta\\frac{\\partial L}{\\partial w_i}',w.map((v,i)=>fmt(v)+'-('+fmt(t.rate)+')('+fmt(grad[i])+')='+fmt(l.updatedWeights[j][i])).concat(fmt(l.biases[j])+'-('+fmt(t.rate)+')('+fmt(l.biasGradients[j])+')='+fmt(l.updatedBiases[j])).join('\\\\')],
 result:['Recalculate prediction','Compare before and after this single-sample update. Replay previews the update without changing the trained model.','L_{old}\\to L_{new}',fmt(t.loss)+'\\to '+fmt(t.newLoss)+'\\quad\\hat y='+fmt(t.newPrediction)]
 }
 const [title,desc,formula,result]=equations[op.kind]
 return <><div className="stage-head"><span>{s.replay?'REPLAY':'OPERATION'} {s.phase+1}/{s.steps.length}</span><span>Layer {op.layer+1} · Neuron {j+1}</span></div><div className="dash-meter"><i style={{width:100*(s.phase+1)/s.steps.length+'%'}}/></div><h3>{title}</h3><p>{desc}</p><div className="equation"><MathView tex={formula} block/></div><div className="equation substituted"><MathView tex={'\\begin{gathered}'+result+'\\end{gathered}'} block/></div><div className="trace-meta"><span>Target <b>{t.sample.y}</b></span><span>Prediction <b>{fmt(t.prediction)}</b></span><span>Loss <b>{fmt(t.loss)}</b></span></div></>
}
