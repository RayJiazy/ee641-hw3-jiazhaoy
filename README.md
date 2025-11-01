# EE 641 - Homework 3: Attention Mechanisms and Transformers


**Name** Zhaoyan Jia

**USC email address** jiazhaoy@usc.edu



## Structure

- **`problem1/`** - Multi-head attention implementation and analysis
- **`problem2/`** - Positional encoding extrapolation experiments


## Requirements

```bash
pip install torch>=2.0.0 numpy>=1.24.0 matplotlib>=3.7.0 tqdm>=4.65.0
```

## Quick Start

### Problem 1: Multi-Head Attention
```bash
cd problem1
python generate_data.py --seed 641
python train.py
python analyze.py
```

### Problem 2: Positional Encoding
```bash
cd problem2
python generate_data.py --seed 641
python train.py --encoding sinusoidal
python train.py --encoding learned
python train.py --encoding none
python analyze.py
```
