# MNIST Targeted JSMA Project Starter

This is a minimal PyTorch project for an ECE 456 final project on the Jacobian-based Saliency Map Attack (JSMA) against MNIST.

## Files

- `requirements.txt` - Python dependencies
- `model.py` - small CNN for MNIST
- `data_utils.py` - MNIST loaders using `torchvision`
- `train_model.py` - trains the baseline classifier
- `jsma_attack.py` - targeted JSMA implementation using pixel-pair saliency
- `run_attack.py` - attacks correctly classified test images and saves metrics/examples

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Train the model

```bash
python train_model.py --epochs 5 --output-dir artifacts
```

This will save the best checkpoint to:

```bash
artifacts/mnist_cnn.pt
```

## 2. Run targeted JSMA

```bash
python run_attack.py --model-path artifacts/mnist_cnn.pt --num-samples 100 --theta 1.0 --gamma 0.15 --output-dir attack_outputs
```

## Outputs

The attack script saves:

- `attack_outputs/jsma_results.csv` - per-sample results
- `attack_outputs/summary.json` - summary metrics
- `attack_outputs/jsma_examples.png` - original / adversarial / perturbation images