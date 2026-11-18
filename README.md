# 🛡️ FL-NIDS — Federated Network Intrusion Detection System

> **Privacy-preserving NIDS training** — A PyTorch flow classifier trained across distributed clients on **CIC-IDS2017** via **Flower (FedAvg)**, ensuring raw traffic never leaves the node.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Flower](https://img.shields.io/badge/Flower-1.43-FF6B35?logo=flower&logoColor=white)](https://flower.dev)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Status](https://img.shields.io/badge/Status-In%20Development-orange)](https://github.com/drakaris-ab/FL-NIDS)

---

## 🎯 Project Overview

**FL-NIDS** addresses a fundamental challenge in network security: **how to train a powerful intrusion detection model across multiple organizations without sharing sensitive network traffic**.

Traditional centralized NIDS training requires aggregating raw flow data (PCAPs, NetFlow, Zeek logs) — exposing proprietary traffic patterns, internal topology, and potentially PII. FL-NIDS solves this by bringing the **model to the data** via federated learning.

### Key Innovations

| Challenge | Solution |
|-----------|----------|
| **Data Privacy** | Raw flows never leave client premise; only encrypted model updates transmitted |
| **Non-IID Drift** | Dirichlet partitioning (α=0.1) + **FedProx** proximal term (μ=0.01) |
| **Class Imbalance** | **Focal Loss** (γ=2.0) + **SMOTE** per-client oversampling |
| **Rare Attack Recall** | Macro F1 optimization for DoS, Port-Scan, Brute-Force, Web Attack, Botnet |
| **Model Inversion** | **DP-SGD** (ε=1.0, δ=1e-5) + Gaussian noise on gradients |
| **Poisoning Resistance** | **Secure Aggregation** (Bonawitz et al.) + Byzantine-robust Krum |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           FL-NIDS FEDERATED ECOSYSTEM                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────┐  │
│   │  Client 1   │     │  Client 2   │     │  Client 3   │ ... │ Client N│  │
│   │  (Enterprise)│     │  (ISP)      │     │  (Cloud)    │     │  (Edge) │  │
│   ├─────────────┤     ├─────────────┤     ├─────────────┤     ├─────────┤  │
│   │ CIC-IDS2017 │     │ CIC-IDS2017 │     │ CIC-IDS2017 │     │CIC-IDS  │  │
│   │  Partition  │     │  Partition  │     │  Partition  │     │Partition│  │
│   │  (Dirichlet)│     │  (Dirichlet)│     │  (Dirichlet)│     │(Dirich) │  │
│   ├─────────────┤     ├─────────────┤     ├─────────────┤     ├─────────┤  │
│   │ Local Train │     │ Local Train │     │ Local Train │     │Local    │  │
│   │ (FedProx +  │     │ (FedProx +  │     │ (FedProx +  │     │Train    │  │
│   │  Focal Loss)│     │  Focal Loss)│     │  Focal Loss)│     │(FedProx)│  │
│   └──────┬──────┘     └──────┬──────┘     └──────┬──────┘     └────┬────┘  │
│          │                   │                   │                   │       │
│          │  Encrypted Δw     │  Encrypted Δw     │  Encrypted Δw     │       │
│          ▼                   ▼                   ▼                   ▼       │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │                    SECURE AGGREGATION SERVER                        │   │
│   │  (Flower + gRPC + TLS) — FedAvg / FedProx / FedOpt                 │   │
│   │  • Byzantine-robust Krum filtering                                 │   │
│   │  • DP-SGD noise addition (ε=1.0)                                   │   │
│   │  • Model checkpointing to MLflow                                   │   │
│   └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │                    GLOBAL MODEL EVALUATION                          │   │
│   │  • Macro F1, Per-class Recall, FPR@95%TPR                          │   │
│   │  • Centralized baseline comparison                                 │   │
│   │  • Communication cost (MB/round)                                   │   │
│   └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Dataset: CIC-IDS2017

| Split | Samples | Classes | Description |
|-------|---------|---------|-------------|
| **Benign** | ~2.2M | 1 | Normal traffic |
| **DoS (Hulk, GoldenEye, Slowloris, SlowHTTPTest)** | ~560K | 4 | Flooding attacks |
| **PortScan** | ~158K | 1 | Reconnaissance |
| **Brute-Force (Web, SSH, FTP)** | ~15K | 3 | Credential stuffing |
| **Web Attack (XSS, SQLi, Brute)** | ~2K | 3 | Application layer |
| **Botnet (ARES)** | ~1.9K | 1 | C2 traffic |
| **Infiltration** | ~36 | 1 | APT-style |
| **DDoS (LOIC)** | ~128K | 1 | Volumetric |

**Total**: ~2.8M flows, 78 features (NetFlow v9 + statistical)

### Non-IID Simulation (Dirichlet α=0.1)
```
Client 1: Benign 80%, DoS 15%, PortScan 5%
Client 2: Benign 60%, DoS 10%, Botnet 20%, Web 10%
Client 3: Benign 70%, BruteForce 20%, Infiltration 10%
...
```
Ensures realistic label distribution skew across organizations.

---

## 🧠 Model Architecture

### Flow Classifier (PyTorch)

```python
class FlowClassifier(nn.Module):
    """
    Lightweight MLP for real-time flow classification.
    Input: 78-dim flow features (standardized)
    Output: 15-class logits (Benign + 14 attack types)
    """
    def __init__(self, input_dim=78, hidden_dims=[256, 128, 64], num_classes=15, dropout=0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)
```

**Parameters**: ~85K (fits in <1MB for efficient FL communication)

### Loss Functions

| Loss | Formula | Purpose |
|------|---------|---------|
| **Focal Loss** | `FL = -α(1-p_t)^γ log(p_t)` | Down-weights easy benign samples (γ=2.0) |
| **FedProx** | `L_fedprox = L_local + (μ/2)||w - w_global||²` | Constrains drift (μ=0.01) |
| **DP-SGD** | `g_priv = clip(g, C) + N(0, σ²C²)` | Gradient privacy (σ=1.2) |

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.11+**
- **CUDA 12.1+** (recommended for GPU training)
- **Flower 1.43+**
- **CIC-IDS2017 dataset** (download separately)

### Installation
```bash
# Clone repository
git clone https://github.com/drakaris-ab/FL-NIDS.git
cd FL-NIDS

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install pre-commit hooks
pre-commit install
```

### Dataset Setup
```bash
# Download CIC-IDS2017 (from UNB/Canadian Institute for Cybersecurity)
# Place CSV files in data/raw/
# Expected: Friday-WorkingHours.pcap.csv, etc.

# Preprocess & create federated splits
python -m preprocessing.create_splits \
    --input-dir data/raw \
    --output-dir data/client_splits \
    --num-clients 10 \
    --dirichlet-alpha 0.1 \
    --test-size 0.2
```

### Run Federated Training

#### 1. Start Flower Server (Terminal 1)
```bash
python -m federated.server \
    --num-rounds 50 \
    --min-fit-clients 5 \
    --min-evaluate-clients 5 \
    --strategy fedprox \
    --mu 0.01 \
    --dp-epsilon 1.0 \
    --secure-aggregation
```

#### 2. Start Clients (Terminals 2-N)
```bash
# Client 1
python -m clients.client \
    --client-id 1 \
    --data-path data/client_splits/client_1 \
    --server-address localhost:8080 \
    --local-epochs 3 \
    --batch-size 256 \
    --focal-loss --gamma 2.0

# Client 2, 3, ... (repeat with different --client-id)
```

#### 3. Centralized Baseline (for comparison)
```bash
python -m experiments.centralized_baseline \
    --data-path data/centralized \
    --epochs 50 \
    --focal-loss
```

---

## 📁 Project Structure

```
FL-NIDS/
├── attacks/                 # Adversarial attack implementations
│   ├── model_inversion.py   # Gradient inversion attacks
│   ├── poisoning.py         # Label-flip, backdoor attacks
│   └── membership_inference.py
│
├── clients/                 # Flower client implementations
│   ├── client.py            # Base client with FedProx + Focal Loss
│   ├── dp_client.py         # DP-SGD enabled client
│   └── secure_client.py     # Secure aggregation client
│
├── data/                    # Data directory (gitignored)
│   ├── raw/                 # Original CIC-IDS2017 CSVs
│   ├── processed/           # Standardized, feature-engineered
│   ├── client_splits/       # Dirichlet-partitioned per-client data
│   ├── centralized/         # Combined for baseline training
│   └── federated/           # FL-ready dataset objects
│
├── data_distribution/       # Non-IID analysis & visualization
│   ├── dirichlet.py         # Dirichlet partitioning logic
│   ├── visualize.py         # Class distribution plots
│   └── stats.py             # Statistical divergence metrics
│
├── defenses/                # Privacy & robustness defenses
│   ├── dp_sgd.py            # Opacus integration for DP-SGD
│   ├── secure_aggregation.py# Bonawitz protocol implementation
│   ├── fedprox.py           # FedProx proximal term
│   └── krum.py              # Byzantine-robust aggregation
│
├── evaluation/              # Metrics & evaluation utilities
│   ├── metrics.py           # Macro F1, per-class recall, FPR@TPR
│   ├── calibration.py       # Reliability diagrams, ECE
│   ├── robustness.py        # Adversarial evaluation
│   └── privacy.py           # Privacy accounting (RDP)
│
├── experiments/             # Experiment scripts & configs
│   ├── configs/             # YAML configs for sweeps
│   ├── federated_training.py# Main FL training loop
│   ├── centralized_baseline.py
│   ├── ablation_studies.py  # FedProx vs FedAvg, DP impact, etc.
│   └── hyperparameter_sweep.py # Optuna integration
│
├── federated/               # Flower strategy & server logic
│   ├── strategies/          # Custom strategies (FedProx, FedOpt, etc.)
│   ├── server.py            # Server entry point
│   └── aggregation.py       # Secure aggregation coordinator
│
├── models/                  # Model definitions
│   ├── flow_classifier.py   # Main MLP classifier
│   ├── autoencoder.py       # For anomaly detection baseline
│   └── heads/               # Task-specific heads
│
├── notebooks/               # Jupyter notebooks for EDA
│   ├── 01_data_exploration.ipynb
│   ├── 02_non_iid_analysis.ipynb
│   ├── 03_training_curves.ipynb
│   └── 04_privacy_analysis.ipynb
│
├── preprocessing/           # Data preprocessing pipeline
│   ├── create_splits.py     # Dirichlet partitioning script
│   ├── feature_engineering.py # Feature selection, scaling
│   ├── label_mapping.py     # 15-class label encoding
│   └── utils.py
│
├── results/                 # Generated outputs (gitignored)
│   ├── plots/               # Training curves, confusion matrices
│   ├── models/              # Checkpoints
│   └── logs/                # MLflow runs
│
├── tests/                   # Unit & integration tests
│   ├── test_data_splits.py
│   ├── test_fedprox.py
│   ├── test_dp_sgd.py
│   └── test_secure_agg.py
│
├── .github/
│   └── workflows/           # CI/CD pipelines
│       ├── test.yml
│       ├── lint.yml
│       └── train.yml
│
├── requirements.txt         # Full dependencies
├── requirements-core.txt    # Minimal dependencies
├── pyproject.toml          # Build config, tool settings
├── .pre-commit-config.yaml  # Black, Ruff, hooks
├── .gitignore
└── README.md
```

---

## ⚙️ Configuration

### Federated Training Config (`experiments/configs/fedprox.yaml`)
```yaml
federated:
  num_rounds: 50
  min_fit_clients: 5
  min_evaluate_clients: 5
  fraction_fit: 0.5
  fraction_evaluate: 0.5

strategy:
  name: "FedProx"
  mu: 0.01                    # Proximal term weight
  dp_epsilon: 1.0            # Differential privacy budget
  dp_delta: 1e-5
  max_grad_norm: 1.0         # Gradient clipping
  secure_aggregation: true   # Enable Bonawitz protocol

client:
  local_epochs: 3
  batch_size: 256
  learning_rate: 1e-3
  weight_decay: 1e-4
  focal_loss: true
  focal_gamma: 2.0
  focal_alpha: 0.25
  smote: true                # Per-client SMOTE oversampling
  smote_k_neighbors: 5

model:
  architecture: "FlowClassifier"
  hidden_dims: [256, 128, 64]
  dropout: 0.3
  input_dim: 78
  num_classes: 15

evaluation:
  metrics: ["macro_f1", "per_class_recall", "fpr_at_95_tpr", "ece"]
  centralized_baseline: true
  attack_evaluation: true
```

---

## 📈 Expected Results (Targets)

| Metric | Centralized Baseline | FL-NIDS (Target) | Delta |
|--------|---------------------|------------------|-------|
| **Macro F1** | 0.94 | ≥ 0.91 | ≤ -0.03 |
| **DoS Recall** | 0.98 | ≥ 0.95 | ≤ -0.03 |
| **PortScan Recall** | 0.99 | ≥ 0.96 | ≤ -0.03 |
| **Brute-Force Recall** | 0.87 | ≥ 0.80 | ≤ -0.07 |
| **Web Attack Recall** | 0.72 | ≥ 0.65 | ≤ -0.07 |
| **Botnet Recall** | 0.91 | ≥ 0.85 | ≤ -0.06 |
| **FPR @ 95% TPR** | 0.02 | ≤ 0.03 | +0.01 |
| **Comm. Cost** | N/A | < 50 MB/round | — |

---

## 🔬 Research Roadmap

### Phase 1: Foundation (Current)
- [x] Project structure & dependencies
- [x] CIC-IDS2017 preprocessing pipeline
- [x] Dirichlet non-IID partitioning
- [ ] FedAvg baseline implementation
- [ ] Centralized training baseline

### Phase 2: Privacy & Robustness
- [ ] FedProx implementation (μ-scheduling)
- [ ] Focal Loss + SMOTE integration
- [ ] DP-SGD with Opacus (ε=1.0)
- [ ] Secure Aggregation (Bonawitz)
- [ ] Krum / Multi-Krum Byzantine defense

### Phase 3: Advanced FL
- [ ] FedOpt (FedAdam, FedYogi)
- [ ] Personalization (FedPer, pFedMe)
- [ ] Communication compression (Top-K, Quantization)
- [ ] Asynchronous FL (FedAsync)
- [ ] Cross-silo vs Cross-device evaluation

### Phase 4: Security Hardening
- [ ] Model inversion attack evaluation
- [ ] Membership inference resistance
- [ ] Poisoning attack benchmarks
- [ ] Certified robustness (randomized smoothing)

### Phase 4: Production
- [ ] Docker/K8s deployment
- [ ] MLflow experiment tracking
- [ ] Prometheus/Grafana monitoring
- [ ] Real-time inference API (FastAPI)
- [ ] ONNX export for edge deployment

---

## 📚 References

### Federated Learning
- McMahan et al., *"Communication-Efficient Learning of Deep Networks from Decentralized Data"* (FedAvg, 2017)
- Li et al., *"Federated Optimization in Heterogeneous Networks"* (FedProx, 2020)
- Reddi et al., *"Adaptive Federated Optimization"* (FedOpt, 2021)
- Bonawitz et al., *"Practical Secure Aggregation for Privacy-Preserving ML"* (2017)

### Privacy
- Abadi et al., *"Deep Learning with Differential Privacy"* (DP-SGD, 2016)
- Nasr et al., *"Comprehensive Privacy Analysis of Deep Learning"* (Model Inversion, 2019)
- Zhang et al., *"Poisoning Attacks on Federated Learning"* (2022)

### NIDS & CIC-IDS2017
- Sharafaldin et al., *"Developing a New Approach for Detecting Network Intrusion"* (CIC-IDS2017, 2018)
- Lin et al., *"Federated Learning for Network Intrusion Detection"* (2021)
- Mothukuri et al., *"A Survey on Security and Privacy of Federated Learning"* (2021)

### Class Imbalance
- Lin et al., *"Focal Loss for Dense Object Detection"* (2017)
- Chawla et al., *"SMOTE: Synthetic Minority Over-sampling Technique"* (2002)

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feat/your-feature`
3. Run pre-commit: `pre-commit run --all-files`
4. Add tests for new functionality
5. Commit with conventional commits: `git commit -m 'feat: add your feature'`
6. Push and open Pull Request

### Development Setup
```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v --cov=federated --cov=clients --cov=defenses

# Run linting
ruff check .
black --check .

# Type checking
mypy federated/ clients/ defenses/
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👨‍💻 Author

**Abhighayn Bakshi** — Systems Engineer (LLM Integration · Networking & Cloud Infrastructure)  
📍 Kolkata, West Bengal, India  
🔗 [GitHub](https://github.com/drakaris-ab) • [LinkedIn](https://linkedin.com/in/abhighayn-bakshi)

---

## 🙏 Acknowledgments

- [Flower](https://flower.dev/) — Friendly federated learning framework
- [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) — Canadian Institute for Cybersecurity
- [Opacus](https://opacus.ai/) — PyTorch DP-SGD library
- [imbalanced-learn](https://imbalanced-learn.org/) — SMOTE & resampling
- [PyTorch](https://pytorch.org/) — Deep learning framework

---

> *"Privacy is not an option, it's a requirement. FL-NIDS proves we can have both security and privacy in network defense."*