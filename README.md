# AI-Driven Bio-Signal Fusion for Real-Time Cardiac Risk Prediction

An interactive and educational healthcare analytics platform demonstrating multi-sensor bio-signal fusion for real-time cardiac risk estimation in wearable systems.

This project showcases how clinical readings (ECG & PPG) combined with context sensors (3-axis accelerometer, skin temperature, and SpO2) can be processed and fused by AI classifiers (Random Forest & Deep Neural Networks) to accurately detect cardiac emergencies while minimizing false alarms (e.g. distinguishing physical exertion from panic or heart attacks).

---

## Project Structure

```text
cardiac_risk_prediction_system/
│
├── ml_core/                          # Machine Learning Pipeline
│   ├── generator.py                  # Bio-signal wave and feature generators
│   ├── fusion_model.py               # ML training and boundary testing script
│   └── pipeline_demo.ipynb           # Jupyter Notebook signal visualization & walkthrough
│
├── dashboard/                        # Interactive Frontend Simulation
│   ├── index.html                    # Glassmorphism UI Layout
│   ├── styles.css                    # Futuristic Dark Mode Styling
│   └── app.js                        # Scrolling Wave Oscilloscopes & Live AI Fusion
│
└── README.md                         # Documentation (This file)
```

---

## Bio-Signal Fusion Architecture

```mermaid
graph TD
    subgraph Sensors ["Wearable Sensor Array"]
        ECG["ECG (Chest Strap)"]
        PPG["PPG (Wrist/Ring)"]
        ACC["3-Axis Accelerometer"]
        SpO2["SpO2 (Pulse Oximeter)"]
        TEMP["Skin Temperature"]
    end

    subgraph Features ["Feature Extraction"]
        ECG_F["Heart Rate, HRV (SDNN, RMSSD), ST-segment Shift"]
        PPG_F["Pulse Rate, Pulse Amplitude"]
        PTT["Pulse Transit Time (ECG-to-PPG latency)"]
        ACC_F["Movement Intensity Index"]
        VITAL_F["Mean O2 Saturation & Temp"]
    end

    subgraph AI ["AI Fusion Engine (Scikit-Learn / JS Model)"]
        CL["Softmax Multi-Sensor Fusion Classifier"]
    end

    subgraph Outputs ["Risk Warnings & Diagnosis"]
        Low["Low Risk: Normal / Exercise"]
        Mod["Moderate Risk: Stress / Fidgeting"]
        High["High Risk: Arrhythmia (AFib)"]
        Crit["Critical Risk: Heart Attack (MI) / Hypoxia"]
    end

    ECG --> ECG_F
    PPG --> PPG_F
    ECG & PPG --> PTT
    ACC --> ACC_F
    SpO2 & TEMP --> VITAL_F
    
    ECG_F & PPG_F & PTT & ACC_F & VITAL_F --> CL
    CL --> Outputs
```

---

## Getting Started

### 1. Running the Interactive Simulation Dashboard

The frontend dashboard runs entirely in the browser using HTML5 Canvas rendering for performance.

#### Method A: Direct File Execution
Simply open `dashboard/index.html` in any modern web browser (Chrome, Edge, Firefox, or Safari).

#### Method B: Local Server (Recommended)
To prevent local file access policy restrictions in some browsers, start a simple Python web server:
1. Open a terminal and navigate to the project directory.
2. Start the server:
   ```bash
   python -m http.server 8000 -d dashboard
   ```
3. Open your browser and navigate to: `http://localhost:8000`

---

### 2. Running the Python Machine Learning Core

The ML Core simulates data generation, features extraction, trains classifiers, saves them, and validates boundary scenarios.

#### Prerequisites
Create a Python virtual environment and install the required dependencies:

```bash
# Navigate to project root
cd cardiac_risk_prediction_system

# Create virtual environment
python -m venv venv
venv\Scripts\activate # On Windows

# Install libraries
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
```

#### Run training pipeline script:
```bash
python ml_core/fusion_model.py
```
This script will:
- Synthesize a tabular dataset (`data/synthetic_cardiac_features.csv`).
- Train a **Random Forest Classifier** and a **Neural Network (MLP) Classifier**.
- Print accuracy, precision, recall, and SHAP-like feature importances.
- Output serialization binaries inside `models/`.
- Validate the models against clinical edge-case test vectors.

#### Run Jupyter Notebook walk-through:
```bash
jupyter notebook ml_core/pipeline_demo.ipynb
```
Open `pipeline_demo.ipynb` to view:
- Comparative plots of synthetic ECG wave morphologies (Normal, Arrhythmia, and MI ST-segment baseline elevation).
- Synchronization delay (Pulse Transit Time) between ECG R-peak and PPG systolic peaks.
- Scatter plots showing how Accelerometer activity index acts as context to distinguish Exercise from Stress/Heart Attacks.
- Feature importance bars of fused biological channels.

---

## Clinical Simulation Scenarios

Use the dashboard controls to switch between the following simulated patient states:
- **Normal Rest**: Baseline sinus rhythm. Risk level **LOW**.
- **Exercise Workout**: Elevated heart rate ($>140$ bpm) and skin temp, but high Accelerometer motion ($>1.2g$). The AI understands this is physiological exercise and marks the risk as **LOW** (avoiding false alarms).
- **Atrial Fibrillation (AFib)**: Highly irregular, fluctuating R-R intervals and PPG peaks, with the P-wave flattened in ECG. Risk level **HIGH**.
- **Heart Attack (MI)**: Persistent elevation of the ECG ST-segment, tachycardia, low HRV, and zero movement. Risk level **CRITICAL**.
- **Severe Hypoxia**: Blood oxygen saturation dropping below $85\%$. Risk level **CRITICAL**.
- **Panic / Stress**: Elevated heart rate ($110+$ bpm) at rest (zero activity index) with low HRV. Risk level **MODERATE**.
