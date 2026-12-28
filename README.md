# Backpropagation Neural Network Playground

An interactive, browser-based learning lab that shows the actual math behind a multilayer neural network. Built in TypeScript without a tensor/autodiff library, backend server, database, or API key.

[![Live demo — GitHub Pages](https://img.shields.io/badge/Live%20demo-GitHub%20Pages-38bdf8)](https://priyanshuneerajsingh2428-ai.github.io/Build-an-Interactive-Backpropagation-Neural-Network-Playground/)

The demo becomes available once the Pages workflow succeeds.

## Features

- Training dashboard: loss, accuracy, epochs, best accuracy, gradient norms, confusion matrix, predicted probabilities, weight/bias heatmap, and CSV export.
- Interactive Canvas network with clickable neurons and weights; synchronized KaTeX forward/backward operation traces.
- Editable initial weights, biases, input dimensions, layer count and width, activation, seed, learning rate, batch size and loss target.
- XOR, AND, OR, NAND, moons, spiral and custom training datasets.
- Single-operation / single-sample / epoch training modes, replay, parameter-update animation, and keyboard shortcuts.
- Real prediction-region heatmap for two-feature inputs.
- Gradient-flow experiments with depths up to 12, initialization scaling, activation comparison and deterministic seed.
- Theory and a complete, calculated 2–2–1 worked example that can be loaded into the simulator.

## Screenshots

### Training dashboard

![Training dashboard](docs/dashboard.jpg)

### Interactive playground

![Interactive neural network playground](docs/playground.jpg)

## Local development

Requires Node.js 20.19+ or 22.12+.

```bash
npm ci
npm run dev
npm test
npm run build
```

All application assets are local. There are no runtime API calls. The already-loaded page can continue offline; for offline reload, serve a local build.

## Model and math

Each layer computes **z = Wa + b**, then **a = f(z)**. The binary output uses sigmoid. Hidden activations can be sigmoid, tanh, ReLU, leaky ReLU, or linear. Binary cross-entropy is evaluated stably from the output logit. Alternative losses are mean squared error (scalar binary output) and half squared error.

For sigmoid + BCE, the output error is **δ = p − y**. For other loss combinations the output error is the loss derivative times the activation derivative. Hidden-layer error signals use the transpose of the following layer's original weights, multiplied elementwise by activation derivatives.

Weight gradient is the outer product of error signal and layer input. Bias gradient equals the error signal. All gradients are evaluated before changing parameters; mini-batch gradients are averaged and then simultaneously applied using gradient descent.

Single-sample mode uses SGD and displays one exact parameter update. Epoch mode uses the selected batch size; replay displays a representative single-sample update from the final batch, not the actual averaged batch update. The dashboard shows metrics on the training set, not an independent held-out test set. Convergence requires perfect training classification and the configured mean loss target. The experiment page supports deeper networks solely for gradient analysis. Softmax, its Jacobian, and categorical cross-entropy are provided as math primitives, but optional multiclass UI is not implemented.

## Verified reference configuration

XOR, 2–4–4–1, tanh hidden layers, sigmoid output, seed 42, BCE, learning rate 0.4, batch size 4. Numerical gradient tests compare every parameter with central finite differences (tolerance 1e-6), using five activations and three losses.

## Test results

- 23 automated tests pass, including central finite-difference checks of every weight and bias across 15 activation/loss combinations and deterministic XOR convergence.
- Production build passes locally and in GitHub Actions.
- Desktop and mobile browser smoke tests pass for training, step controls, CSV export and page navigation, with no JavaScript errors or external runtime calls.

## Deploy

**Live demonstration (available after Pages is enabled):** [https://priyanshuneerajsingh2428-ai.github.io/Build-an-Interactive-Backpropagation-Neural-Network-Playground/](https://priyanshuneerajsingh2428-ai.github.io/Build-an-Interactive-Backpropagation-Neural-Network-Playground/)

The GitHub Actions workflow installs locked dependencies, runs tests, builds the static application and deploys to GitHub Pages. Vite uses this repository's exact project-site base path.

Repository owners should enable **Settings → Pages → Source → GitHub Actions**. The workflow attempts Pages enablement, but if the GitHub token cannot create the Pages site the owner must enable that setting and rerun the failed workflow.

## Technology

React 18 · TypeScript · Vite · Tailwind CSS · Zustand · React Router · KaTeX · Canvas · Chart.js · Vitest · GitHub Actions.
