[English](README.md) | Deutsch

# Surrogatmodellierung & Data-Drift-Monitoring für Reinforcement Learning (LunarLander-v3)

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-ee4c2c)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6-f7931e)
![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-brightgreen)
![NannyML](https://img.shields.io/badge/MLOps-NannyML-purple)

> **Projekt-Kontext:** Dieses Projekt entstand ursprünglich als Hausarbeit im Rahmen eines Universitätskurses (*Data Science mit Reinforcement Learning*). Um die Reproduzierbarkeit und Wartbarkeit zu gewährleisten, wurde das ursprüngliche Jupyter-Notebook überarbeitet und in wiederverwendbare Python-Module (`src/`) modularisiert, die die Bereiche RL-Auswertung, Feature-Engineering, Surrogatmodellierung und Überwachung von Datenverschiebungen abdecken.

![LunarLander-v3 PPO Agent Landing](assets/lunar_lander_demo.gif)

## Überblick & Zielsetzung
Reinforcement-Learning-Umgebungen (RL) sind im großen Maßstab rechenintensiv zu simulieren. Dieses Projekt führt durch einen durchgängigen Workflow des maschinellen Lernens, von der Analyse des Verhaltens eines trainierten RL-Agenten über die Annäherung an die Umgebungsdynamik mit einem schlanken neuronalen Ersatzmodel, bis hin zur Reduzierung der Trainingsdaten um 90 % und der Überwachung von Verteilungsverschiebungen:

1. **RL-Baseline & Feature Engineering:** Laden bzw. Trainieren eines PPO-Agenten auf `LunarLander-v3`, Berechnung eines eigenen Treibstoff-Features sowie Analyse der Korrelationsstabilität über wiederholte Evaluationsläufe.
2. **PyTorch-Surrogatmodell:** Aufbau eines Feedforward-Netzes (`SurrogateNet`) zur Vorhersage von Zustandsübergängen aus 150.000 simulierten Schritten inklusive Early Stopping und optionalem Hyperparameter-Tuning (`skorch` + `RandomizedSearchCV`).
3. **Datenreduktion & MLOps-Monitoring:** Kompression des Datensatzes um 90 % mittels `MiniBatchKMeans` sowie Validierung der Verteilungstreue über Wasserstein-Distanz (EMD), Kolmogorov-Smirnov-Test (KS) und **NannyML**.

## Zentrale Ergebnisse

| Stufe | Methode / Setup | Ergebnis |
| :--- | :--- | :--- |
| **RL-Baseline** | PPO (`MlpPolicy`) auf `LunarLander-v3` (1,5 Mio. Steps) | Mean Reward: **~272** |
| **Korrelationsanalyse** | 10 Durchläufe × 100 Episoden (Treibstoff vs. Reward) | Hohe Varianz ($r \in [-0{,}57,\ +0{,}48]$) ---> Kein stabiler linearer Zusammenhang |
| **Surrogatmodell** | PyTorch-MLP (`12 → 128 → 128 → 8`), 150k Transitionen | Validierungs-MSE: **~0,017 – 0,019** |
| **Datenreduktion & Drift** | `MiniBatchKMeans` (150k → 15k) + NannyML | **90 % Datenreduktion**; alle kontinuierlichen Zustands-Features (`obs_0`–`obs_5`) bleiben unter `0,05` EMD, leichte Drift-Alerts nur bei diskreten/binären Features (`a`, `obs_6`) |

![NannyML Univariate Drift Analysis](assets/nannyml_drift_overview.png)

## Wichtigste Erkenntnisse
* **Treibstoffverbrauch erklärt den Reward nicht zuverlässig:** Da eine sichere Landung (+100) und ein Absturz (-100) das Belohnungssignal im Vergleich zu den geringen Motorabzügen pro Frame dominieren, zeigt der Treibstoffverbrauch keine konsistente lineare Korrelation mit der Belohnung pro Episode.
* **CPU-Effizienz bei kompakten MLPs:** Sowohl bei der PPO-Inferenz/dem PPO-Training als auch bei kleinen 2-schichtigen Surrogat-MLPs vermeidet die CPU-Ausführung den Overhead bei der Übertragung vom Host zum Gerät und hält die Pipeline schlank.
* **Praxisnahes Drift-Monitoring:** Die Anwendung von NannyMLs `UnivariateDriftCalculator` validiert den K-Means-Downsampling-Schritt und zeigt, wie Verschiebungen der Eingabeverteilung überwacht werden können, sobald ein Surrogatmodell bereitgestellt ist.

## Repository-Struktur
```text
lunar-lander-surrogate-mlops/
├── README.md
├── README.de.md
├── requirements.txt
├── assets/
│   ├── lunar_lander_demo.gif
│   └── nannyml_drift_overview.png   # NannyML-Drift-Visualisierung
├── models/
│   └── PPO-LunarLander.zip          # Vortrainierter PPO-Agent
├── src/
│   ├── __init__.py
│   ├── env_utils.py                 # Gym/Gymnasium-Wrapper, Treibstoff-Feature & Evaluation
│   ├── rl_agent.py                  # PPO-Training/-Laden & Transition-Generierung
│   ├── surrogate.py                 # SurrogateNet, Training, Early Stopping & Skorch-Tuning
│   └── drift_analysis.py            # MiniBatchKMeans-Reduktion, EMD/KS & NannyML-Drift-Check
└── notebooks/
    └── lunar_lander_showcase.ipynb  # Bereinigtes Showcase-Notebook mit Imports aus src/
```

## Setup & Reproduzierbarkeit
**Hinweis:** Getestet mit **Python 3.12** (Python 3.13 führte zu Kompatibilitätsproblemen mit skorch und nannyml). Unter Windows wird Conda / Miniforge empfohlen, um box2d-py ohne C++-Build-Tools zu installieren.

```bash
# 1. Repository klonen
git clone https://github.com/RalphD-Ger/lunar-lander-surrogate-mlops.git
cd lunar-lander-surrogate-mlops

# 2. Umgebung anlegen und aktivieren (Python 3.12)
conda create -n lunar-lander python=3.12 -y
conda activate lunar-lander

# 3. Abhängigkeiten installieren
conda install -c conda-forge swig box2d-py -y   # Empfohlen unter Windows
pip install -r requirements.txt

# 4. Showcase-Notebook starten
jupyter notebook notebooks/lunar_lander_showcase.ipyn
```