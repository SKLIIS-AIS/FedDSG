This paper has been accepted for publication in *Cybersecurity*， and the original author's project link is https://github.com/shenmiren197/FedDSG


# FedDSG: Semantic Bias Filter (SBF) and Geometric Direction Constraint (GDC) for Federated Backdoor Defense
**Official Implementation**

This repository provides the reference implementation of **FedDSG**, a server-side defense framework designed to mitigate backdoor attacks in cross-device federated learning (FL). FedDSG integrates two complementary modules—**Semantic Bias Filter (SBF)** and **Geometric Direction Constraint (GDC)**—and does not require any modification to client-side training procedures.

## Overview

FedDSG includes two server-side components:

### 1. Semantic Bias Filter (SBF)
SBF detects malicious client updates by identifying class-selective amplification patterns in the last-layer bias.  
The method uses a scale‑invariant representation to maintain discriminability under heterogeneous local training dynamics.

### 2. Geometric Direction Constraint (GDC)
GDC employs a small clean anchor dataset to estimate a benign reference direction.  
It applies a directional geometric constraint to suppress adversarial drift in retained updates.  
An optional EMA-smoothed reference can be used to improve temporal stability.

FedDSG preserves the standard FL workflow and is directly compatible with aggregation rules such as FedAvg.

## Quick Start

### 1. Environment Setup
```
conda create -n feddsg python=3.9
conda activate feddsg
pip install -r requirements.txt
```

### 2. Running a Basic Experiment
```
python federated.py   --data=fmnist   --defense=FedDSG   --trigger=CBA   --attack=continuous   --num_agents=50   --backdoor_frac=0.2   --poison_frac=0.1
```

### 3. TensorBoard Visualization
```
tensorboard --logdir logs
```

## Repository Structure
```
FedDSG/
│
├── federated.py        # Main FL loop
├── aggregation.py      # FedDSG implementation and baselines
├── agent.py            # Continuous-attack client
├── agent_single.py     # Single-shot attack client
├── models.py           # CNN architectures
├── utils.py            # Data loading, poisoning, and evaluation
├── options.py          # Argument parser
│
├── distribute/         # Pre-generated non-IID partitions
└── logs/               # Logs and TensorBoard outputs
```

## Core Modules

### aggregation.py
Implements:
- FedAvg and other baseline aggregators
- FedDSG (SBF + GDC)

All logic operates on uploaded model updates Δw. No client data is used.

### agent.py / agent_single.py
Implements local training behavior under:
- Continuous poisoning attacks  
- Single-shot triggering attacks  

### utils.py
Provides:
- IID and Dirichlet non-IID splits  
- Trigger insertion and label modification  
- ACC and ASR computation  
- Utility functions and random seed control  


## Supported Datasets
- MNIST  
- Fashion-MNIST  
- CIFAR-10  
- SVHN  

Datasets are automatically downloaded via `torchvision`.

SVHN：
cd /root/FedDSG/FedDSG/data

aria2c -x 16 -s 16 -k 1M -c \
  -o train_32x32.mat \
  http://ufldl.stanford.edu/housenumbers/train_32x32.mat

aria2c -x 16 -s 16 -k 1M -c \
  -o test_32x32.mat \
  http://ufldl.stanford.edu/housenumbers/test_32x32.mat


CIFAR-10：
cd /root/FedDSG/FedDSG/data

aria2c -x 16 -s 16 -k 1M -c \
  https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz

tar -xzf cifar-10-python.tar.gz
