# NeuroCursor: Securing Identity Through Every Movement

**NeuroCursor** is a behavioral-biometric research prototype that tests whether a short, randomized point-and-click challenge can help confirm an enrolled user's identity. It records mouse movements, turns them into motion features, and scores them against that user's profile. The paper presents it only as a supplemental second-factor check, not as a replacement for a password.

---

> ⚠️ **Prototype Status & Safety Disclaimer** > NeuroCursor is a research demonstration and is **not** production-ready authentication software. Do **not** use real passwords, personal data, or sensitive production credentials.

---

## 👥 Project Team & Contributions

* **Shaurya Saxena**: Lead and corresponding author; research outline, supplemental two-factor framing, mathematical feature design, experimental evaluation, formal analysis, and presentation development.
* **Hamid Abdu Mossa**: Original project concept; lead on the model architecture and end-to-end software system, including backend and frontend development and ML pipeline integration; contributions to experimental analysis.
* **Shreehan Aalok Pathak**: Frontend design and development, model-to-interface integration, and support for model development.
* **Chetan Gangireddy**: Early model-architecture exploration, background research, candidate feature ideas, and support for data loading and ingestion.

> 📝 **Note on Collaboration & Git Commit History** > Much of the development was conducted interactively using VS Code Live Share. As a result, git commit histories across different branches and user profiles may not strictly reflect individual line-by-line contributions or real effort distribution.

---

## 🔄 Demo Workflow

```
[ Register / Log In ]
        │
        ▼
[ 30 Enrollment Sessions ] ──► (Randomized cursor trajectory challenges)
        │
        ▼
[ Chunk Processing ] ───────► (Extract 128-sample x 14-channel matrices)
        │
        ▼
[ CNN-GRU Feature Extractor ]
        │
        ▼
[ Logistic Regression Model ] ──► (Trained against background baseline user data)
        │
        ▼
[ Thresholding & Inference ] ─► (Generates confidence probability + Pass/Fail decision)
```

1. **Authentication:** Create a demo account or log into an existing local account.
2. **Enrollment:** Complete 30 cursor enrollment sessions consisting of short, randomized point-and-click movement tasks.
3. **Data Chunking:** The system standardizes recorded mouse trajectories into 128-sample sequence windows.
4. **Feature Extraction:** A pretrained CNN-GRU deep learning network extracts dense behavioral feature vectors.
5. **Class-Model Training:** A user-specific Logistic Regression classifier is dynamically trained using the user's vectors as positive samples and background dataset vectors as negative samples.
6. **Threshold Calibration:** A decision boundary threshold is tuned under a target false-acceptance constraint.
7. **Verification Inference:** Subsequent authentication attempts evaluate mouse trajectories, yielding an identity probability score and an explicit Pass / Fail output.

> **Note:** Background user baselines are sourced from dataset participants with at least 20 recorded sessions. Interactive model training triggers once the active user completes 30 valid enrollment sessions.

---

## 🏗 System Architecture

The interactive demo and the paper evaluator are separate implementations.
The PyTorch extractor described below supports the legacy demo workflow. The
paper-aligned experiments use the TensorFlow/Keras implementation in
`model/model.py`: Conv1D(32, kernel 5), Conv1D(64, kernel 3), GRU(64),
Dense(32), and a binary sigmoid output for each one-versus-rest verifier.
The complete mapping between the paper, code, and evaluated configurations is
in the [real-data evaluation](results/paper-real-data-2026-07-29/README.md).

### 1. Legacy demo neural architecture (CNN-GRU feature extractor)

The pretrained neural network leverages 1D Convolutional layers for spatially-local kinematics extraction, followed by GRU recurrent layers for sequential trajectory dynamics.

```
128-step x 14-channel trajectory ──► 1D CNN Layers ──► GRU Temporal Modeling ──► Dense Layer ──► User Embedding / Output
```

#### Detailed Network Layers

| Layer Type | Configuration / Output Dimensions | Hyperparameters / Details |
| :--- | :--- | :--- |
| **Input** | $128 \times 14$ | 128 spatial-temporal steps across 14 channels |
| **Conv1D** | 16 Filters | Kernel Size: 5 |
| **Batch Normalization** | — | Accelerates convergence |
| **MaxPool1D** | — | Downsampling |
| **Dropout** | Rate: 0.20 | Regularization |
| **Conv1D** | 32 Filters | Kernel Size: 3 |
| **Conv1D** | 64 Filters | Kernel Size: 3 |
| **MaxPool1D** | — | Downsampling |
| **Conv1D** | 128 Filters | Kernel Size: 3 |
| **GRU** | 256 Hidden Units | Recurrent temporal feature extraction |
| **Dense** | 256 Output Units | Fully connected embedding layer |
| **Dropout** | Rate: 0.30 | Regularization |
| **Dense** | Multiclass Classification | Background user identification head |

**Saved Checkpoints:**
* `best_neurocursor_model.pth`
* `best_neurocursor_val_model.pth`

### 2. Legacy demo verification classifier stage

```
Recorded Cursor Session
        │
        ▼
14-Channel Feature Preprocessing
        │
        ▼
Pretrained CNN-GRU Feature Extractor
        │
        ▼
StandardScaler Normalization
        │
        ▼
Binary Logistic Regression (User vs. Background)
        │
        ▼
Probability Averaging & Thresholding
        │
        ▼
[ ACCEPTED ] or [ REJECTED ]
```

---

## 📐 Feature Engineering

Each 128-sample chunk processes 14 channels derived from time, spatial position, and mouse state:

### Feature Specification Matrix

| Category | Channel Name | Description / Formula |
| :--- | :--- | :--- |
| **Raw Signals** | `time` | Timestamp delta / elapsed time |
| | `relative_x` | $x$ coordinate relative to target origin |
| | `relative_y` | $y$ coordinate relative to target origin |
| | `button_state` | Mouse button state ($0 = \text{released}, 1 = \text{pressed}$) |
| **Velocity** | Horizontal Velocity | $v_x = \frac{\Delta x}{\Delta t}$ |
| | Vertical Velocity | $v_y = \frac{\Delta y}{\Delta t}$ |
| | Speed | $s = \sqrt{v_x^2 + v_y^2}$ |
| **Acceleration** | Horizontal Acceleration | $a_x = \frac{\Delta v_x}{\Delta t}$ |
| | Vertical Acceleration | $a_y = \frac{\Delta v_y}{\Delta t}$ |
| **Jerk** | Horizontal Jerk | $j_x = \frac{\Delta a_x}{\Delta t}$ |
| | Vertical Jerk | $j_y = \frac{\Delta a_y}{\Delta t}$ |
| **Spatial/Kinematic** | Origin Distance | $d = \sqrt{x_{\text{rel}}^2 + y_{\text{rel}}^2}$ |
| | Heading Angle | $\theta = \text{arctan2}(v_y, v_x)$ |
| | Button State Delta | $\Delta$ `button_state` |

### Accepted Input JSON Schemas

**Primary Format:**
```json
{
  "time": 0,
  "relative_x": 0,
  "relative_y": 0,
  "button_state": 0
}
```

**Legacy Format Support:**
```json
{
  "time": 0,
  "coords": [0, 0, 0]
}
```

> **Note:** Any trajectories resulting in incomplete sequence windows containing fewer than 128 samples are safely skipped.

---

## ⚙️ Requirements & Installation

### Requirements
* **Python:** 3.9+
* **Supported Browsers:** Google Chrome, Chromium, Microsoft Edge, Brave, or Playwright Chromium instances.

### Setup Instructions

1. **Clone Repository & Switch Branch:**
   ```bash
   git clone [https://github.com/pathfinders-utd-deep-dive-ai/neurocursor.git](https://github.com/pathfinders-utd-deep-dive-ai/neurocursor.git)
   cd neurocursor
   git switch hamid
   ```

2. **Set Up Python Virtual Environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

3. **Install Dependencies:**
   ```bash
   python3 -m pip install --upgrade pip
   python3 -m pip install eel joblib numpy pandas scipy scikit-learn tensorboard torch
   ```

---

## 🚀 Running the System

### 1. Launch Interactive Desktop Demo

Because paths are configured relative to the `model/` directory, launch the script directly from `model/`:

```bash
cd model
python3 demo.py
```

* **First Run Behavior:** The application will generate a cached feature repository in `model/demo_data/cache/`. User state and trained linear models are stored under `model/demo_data/`.
* **Custom Browser Path Setup (Optional):** If automatic browser detection fails, manually define your Chromium binary path:
  ```bash
  export CHROME_PATH="/path/to/chrome"
  python3 demo.py
  ```

### 2. Train the Background Deep Network (CNN-GRU)

To retrain the base feature extractor on `master_dataset.json`:

```bash
cd model
python3 cnn_grumodel.py
```

#### Training Configuration
* **Optimizer:** AdamW (learning rate: 0.001)
* **Batch Size:** 32
* **Loss Function:** Cross-Entropy Loss with Label Smoothing
* **Regularization:** Dropout, Early Stopping, Seed = 42
* **Logging:** TensorBoard (`tensorboard --logdir runs`)

### 3. Run Benchmark Evaluations

Evaluate system performance on validation and held-out test sets:

```bash
cd model
# Evaluate validation metrics
python3 classify.py

# Evaluate out-of-sample test performance
python3 test.py
```

---

## 📊 Experimental Results

Latest manuscript reporting corrections and the matched unseen-impostor
control are documented in [the pre-submission audit](model/Paper/REVIEWER_CHECKLIST.md)
and [the identity-exclusion results](results/unseen-impostor-control/README.md).
The original dated result bundle below is an immutable historical archive;
current scope clarifications supersede its older narrative. The main evaluation
uses known impostor identities. Written institutional ethics clarification
remains outstanding; see [submission status](model/Paper/SUBMISSION_STATUS.md).

The paper-aligned pipeline was evaluated on 1,330 movements from 266
anonymized user sessions. The primary robustness result reports all 30
session-separated train/validation/test splits in the fixed consecutive seed
grid 0–29 using a fixed full-feature logistic verifier configuration, refit
within each split. Per-user thresholds were calibrated on validation data
only.

| K=5 result | Accuracy | Balanced accuracy | ROC-AUC | FAR | FRR | EER |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **30-split mean (primary)** | 96.05% | 82.82% | 98.78% | 0.63% | 35.89% | 1.49% |
| **Paper CNN–GRU, seed 42** | 89.23% | 80.34% | 96.13% | 8.31% | 30.00% | 7.56% |

On the same seed-42 split, the GRU-only baseline had a lower EER (4.01%) than the
CNN–GRU (7.56%), so the hypothesis that the hybrid would win was rejected.

The ordinary accuracy is inflated by the 9:1 impostor-to-genuine decision
ratio, so balanced accuracy, FAR, FRR, ROC-AUC, and EER must be read alongside
it. Across the 30 fixed splits, macro FAR ranged from 0.00% to 2.14% and macro
FRR ranged from 13.33% to 58.33%. The previously highlighted seed-42
zero-observed-FAR result is retained in the full report only as a descriptive,
post-hoc reproducibility snapshot; it is not the primary estimate.

See the
[complete real-data evaluation](results/paper-real-data-2026-07-29/README.md)
for confusion matrices, ROC curves, all 30 split outcomes, neural and
classical model comparisons, K=1/3/5 analysis, feature ablation, split
sensitivity, statistical analysis, data-quality evidence, per-user results,
CSV tables, machine-readable results, and checksums.

---

## ⚠️ Limitations & Security Considerations

* **Dataset Scale:** Prototype baselines rely on a constrained pool of background users.
* **Hardware Variability:** Kinematic features (acceleration, velocity, jerk) vary across physical hardware, mouse DPI settings, and display resolutions.
* **Conservative Decision Thresholds:** High FRR requires additional threshold tuning.
* **Windowing Constraint:** Fixed 128-sample chunks result in partial chunk discarding for short trajectories.
* **Credentials Storage:** Credentials are currently stored in unencrypted local JSON files for prototype convenience.
* **Authentication Scope:** Behavioral biometrics should serve as a supplemental multi-factor authentication (MFA) signal rather than a standalone login credential.

---

## 🔮 Future Work

- [ ] Expand dataset diversity with additional users, hardware setups, and input device types.
- [ ] Implement adaptive chunking or variable-length sequence models (e.g., Transformers/LSTMs).
- [x] Benchmark against logistic regression, SVM, Random Forest, k-NN, and Gradient Boosting.
- [ ] Incorporate rejected authentications into continuous incremental user retraining loops.
- [ ] Enhance storage security via standard password hashing algorithms (Argon2 / bcrypt) and encrypted biometrics storage.

---

## 🏫 Institutional Context

**NeuroCursor** was developed through the 2026 Deep-Dive AI/ML Summer Research Internship at **The University of Texas at Dallas (UTD)**.
