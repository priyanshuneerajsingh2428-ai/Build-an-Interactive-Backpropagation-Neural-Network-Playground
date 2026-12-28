export type Activation='sigmoid'|'tanh'|'relu'|'leakyRelu'|'linear'
export type Loss='bce'|'mse'|'halfMse'
export interface Layer { weights:number[][]; biases:number[]; activation:Activation }
export interface Network { layers:Layer[]; inputSize:number }
export interface Sample { x:number[]; y:0|1 }
export interface LayerTrace {
 layerId:number; inputs:number[]; weights:number[][]; biases:number[]; weightedSums:number[]; activations:number[]; activationDerivatives:number[]; errorSignals:number[]; weightGradients:number[][]; biasGradients:number[]; inputGradients:number[]; updatedWeights:number[][]; updatedBiases:number[];
}
export interface Trace { layers:LayerTrace[]; sample:Sample; prediction:number; loss:number; rate:number; newPrediction:number; newLoss:number; lossType:Loss; networkAfter:Network }
export interface Gradients { weights:number[][]; biases:number[] }
export interface Epoch { epoch:number; loss:number; accuracy:number; gradientNorm:number; layerNorms:number[]; duration:number }
