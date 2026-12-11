English | [Deutsch](README.de.md)

# Surrogate Modeling & Data-Drift Monitoring for Reinforcement Learning (LunarLander-v3)

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-ee4c2c)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6-f7931e)
![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-brightgreen)
![NannyML](https://img.shields.io/badge/MLOps-NannyML-purple)

> **Project Context:** This project originally started as a university coursework assignment (*Data Science with Reinforcement Learning*). To ensure reproducibility and maintainability, the original Jupyter Notebook was refactored and modularized into reusable Python modules (`src/`) covering RL evaluation, feature engineering, surrogate modeling, and data-drift monitoring.

![LunarLander-v3 PPO Agent Landing](assets/lunar_lander_demo.gif)

## Overview & Objective
Reinforcement Learning (RL) environments are computationally expensive to simulate at scale. This project walks through an end-to-end machine learning workflow, from analyzing a trained RL agent's behavior to approximating the environment dynamics with a lightweight neural surrogate model, downsampling the training data by 90%, and monitoring distribution shifts:

1. **RL Baseline & Feature Engineering:** Load or train a PPO agent on `LunarLander-v3`, engineer a custom fuel-consumption feature, and evaluate correlation stability across repeated rollouts.
2. **PyTorch Surrogate Model:** Build a feedforward neural network (`SurrogateNet`) to predict next-state transitions from 150,000 simulated steps, including early stopping and optional hyperparameter tuning via `skorch` + `RandomizedSearchCV`.
3. **Data Reduction & MLOps Monitoring:** Compress the transition dataset by 90% using `MiniBatchKMeans`, and validate distribution fidelity using Wasserstein distance (EMD), Kolmogorov-Smirnov (KS) tests, and **NannyML**.

## Key Results

| Stage | Method / Setup | Result |
| :--- | :--- | :--- |
| **RL Baseline** | PPO (`MlpPolicy`) on `LunarLander-v3` (1.5M steps) | Mean Reward: **~272** |
| **Correlation Analysis** | 10 runs × 100 episodes (fuel vs. reward) | High variance ($r \in [-0.57, +0.48]$) ---> no stable linear relationship |
| **Surrogate Model** | PyTorch MLP (`12 → 128 → 128 → 8`), 150k transitions | Validation MSE: **~0.017 – 0.019** |
| **Data Reduction & Drift** | `MiniBatchKMeans` (150k → 15k) + NannyML | **90% size reduction**; all continuous state features (`obs_0`–`obs_5`) stay below `0.05` EMD, minor drift alerts only on discrete/binary features (`a`, `obs_6`) |

![NannyML Univariate Drift Analysis](assets/nannyml_drift_overview.png)

## Key Takeaways
* **Fuel usage does not reliably explain reward:** Because safe landing (+100) and crashing (-100) dominate the reward signal compared to small per-frame engine penalties, fuel consumption shows no consistent linear correlation with episode reward.
* **CPU efficiency for compact MLPs:** For both PPO inference/training and small 2-layer surrogate MLPs, CPU execution avoids host-to-device transfer overhead and keeps the pipeline lightweight.
* **MLOps-ready drift validation:** Applying NannyML's `UnivariateDriftCalculator` validates the KMeans downsampling step and demonstrates how input distribution shifts can be monitored once a surrogate model is deployed.

## Repository Structure
```text
lunar-lander-surrogate-mlops/
├── README.md
├── README.de.md
├── requirements.txt
├── assets/
│   ├── lunar_lander_demo.gif
│   └── nannyml_drift_overview.png   # NannyML univariate drift plot
├── models/
│   └── PPO-LunarLander.zip          # Pre-trained PPO agent
├── src/
│   ├── __init__.py
│   ├── env_utils.py                 # Gym/Gymnasium wrappers, fuel feature & evaluation
│   ├── rl_agent.py                  # PPO training/loading & transition generation
│   ├── surrogate.py                 # SurrogateNet, training, early stopping & skorch tuning
│   └── drift_analysis.py            # MiniBatchKMeans reduction, EMD/KS & NannyML drift check
└── notebooks/
    └── lunar_lander_showcase.ipynb  # Streamlined showcase notebook importing from src/
```

## Setup & Reproducibility
**Note:** Tested on **Python 3.12** (Python 3.13 caused compatibility issues with skorch and nannyml). On Windows, using Conda / Miniforge is recommended to install box2d-py without C++ build tools.

```bash
# 1. Clone the repository
git clone https://github.com/RalphD-Ger/lunar-lander-surrogate-mlops.git
cd lunar-lander-surrogate-mlops

# 2. Create and activate environment (Python 3.12)
conda create -n lunar-lander python=3.12 -y
conda activate lunar-lander

# 3. Install dependencies
conda install -c conda-forge swig box2d-py -y   # Recommended on Windows
pip install -r requirements.txt

# 4. Run the showcase notebook
jupyter notebook notebooks/lunar_lander_showcase.ipynb
```
