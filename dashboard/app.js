/**
 * AURA-FUSION Real-time Bio-Signal Fusion & Cardiac Risk Prediction
 * Dashboard Engine (Pure Javascript)
 */

// --- STATE MANAGEMENT ---
let currentState = "Normal"; // Normal, Exercise, Arrhythmia, Myocardial_Infarction, Hypoxia, Stress
let sensorNoiseLevel = 0.1;  // Normalized noise scale
let audioEnabled = false;

// Web Bluetooth BLE Wearable Connection state
let bleDevice = null;
let bleCharacteristic = null;

// User Configured Vitals Baselines
let userPatientId = "A-709";
let userBaseHr = 70;
let userBaseHrv = 35;
let userBaseSpo2 = 98.4;
let userBaseTemp = 36.6;

// Simulated Physiological Vitals (Current Values)
let vitals = {
    hr: 72,
    hrv: 35,
    spo2: 98.4,
    temp: 36.6,
    st: 0.01,
    ptt: 240, // ms
    activity: 0.04
};

// Target values for smooth interpolation
let targetVitals = { ...vitals };

// Buffers for scrolling oscilloscopes
const ecgBuffer = [];
const ppgBuffer = [];
const accBuffer = []; // stores {x, y, z}
const maxBufferSize = 500; // number of points on screen

// Canvas and contexts
let ecgCanvas, ecgCtx;
let ppgCanvas, ppgCtx;
let accCanvas, accCtx;

// Timing and signal generation states
let phase = 0; // phase of current heartbeat cycle (0 to 2*PI)
let lastBeatTime = 0;
let nextBeatDuration = 0.833; // ~72 bpm initially
let sampleTime = 0;
const samplingRate = 250;
const dt = 1.0 / samplingRate;

// Web Audio API context for heartbeat synth
let audioCtx = null;

// AI Fusion model probabilities & weights
let riskLevel = "LOW"; // LOW, MODERATE, HIGH, CRITICAL
let probabilities = {
    Normal: 0.85,
    Exercise: 0.05,
    Arrhythmia: 0.03,
    Myocardial_Infarction: 0.01,
    Hypoxia: 0.02,
    Stress: 0.04
};
let targetProbabilities = { ...probabilities };

let shapWeights = {
    hr: 16,
    hrv: 16,
    st: 16,
    ptt: 16,
    spo2: 16,
    acc: 16
};
let targetWeights = { ...shapWeights };

// --- INITIALIZATION ---
window.addEventListener("DOMContentLoaded", () => {
    initCanvases();
    initEventListeners();
    
    // Start generating data and rendering
    lastBeatTime = performance.now();
    setInterval(updatePhysiology, 1000 / 30); // update vitals parameters at 30Hz
    requestAnimationFrame(renderLoop);
    
    logMessage("AURA-FUSION AI engine ready. Wearable sensor simulation online.", "info");
});

function initCanvases() {
    ecgCanvas = document.getElementById("ecg-canvas");
    ppgCanvas = document.getElementById("ppg-canvas");
    accCanvas = document.getElementById("acc-canvas");
    
    ecgCtx = ecgCanvas.getContext("2d");
    ppgCtx = ppgCanvas.getContext("2d");
    accCtx = accCanvas.getContext("2d");
    
    resizeCanvases();
    window.addEventListener("resize", resizeCanvases);
    
    // Fill buffers with zeros initially
    for (let i = 0; i < maxBufferSize; i++) {
        ecgBuffer.push(0);
        ppgBuffer.push(0);
        accBuffer.push({ x: 0, y: 0.98, z: 0 });
    }
}

function resizeCanvases() {
    [ecgCanvas, ppgCanvas, accCanvas].forEach(canvas => {
        const rect = canvas.parentElement.getBoundingClientRect();
        canvas.width = rect.width;
        canvas.height = rect.height;
    });
}

function initEventListeners() {
    // Scenario Button Clicks
    const buttons = document.querySelectorAll(".btn-scenario");
    buttons.forEach(btn => {
        btn.addEventListener("click", () => {
            buttons.forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            
            const newState = btn.getAttribute("data-state");
            changeState(newState);
        });
    });
    
    // Noise Slider
    const noiseSlider = document.getElementById("sensor-noise");
    noiseSlider.addEventListener("input", (e) => {
        sensorNoiseLevel = parseFloat(e.target.value) / 100.0;
    });
    
    // Audio Toggle
    const audioToggle = document.getElementById("audio-toggle");
    audioToggle.addEventListener("change", (e) => {
        audioEnabled = e.target.checked;
        if (audioEnabled && !audioCtx) {
            audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        }
    });
    
    // Collapsible Settings Toggle
    const settingsToggleBtn = document.getElementById("btn-toggle-settings");
    if (settingsToggleBtn) {
        settingsToggleBtn.addEventListener("click", togglePatientSettings);
    }
    
    // Apply Settings Button
    const applySettingsBtn = document.getElementById("btn-apply-settings");
    if (applySettingsBtn) {
        applySettingsBtn.addEventListener("click", applyPatientProfile);
    }
    
    // Preset Dropdown change listener
    const presetSelect = document.getElementById("pat-preset");
    if (presetSelect) {
        presetSelect.addEventListener("change", (e) => {
            const val = e.target.value;
            if (!val) return; // Custom selection
            
            let name = "A-709", hr = 70, hrv = 35, spo2 = 98.4, temp = 36.6;
            
            if (val === "adult") {
                name = "ADULT-709"; hr = 72; hrv = 35; spo2 = 98.4; temp = 36.6;
            } else if (val === "athlete") {
                name = "ATHLETE-9"; hr = 48; hrv = 75; spo2 = 99.0; temp = 36.5;
            } else if (val === "elderly") {
                name = "ELDER-52"; hr = 82; hrv = 22; spo2 = 96.5; temp = 36.4;
            } else if (val === "copd") {
                name = "COPD-104"; hr = 78; hrv = 30; spo2 = 92.0; temp = 36.7;
            }
            
            // Set input values in UI
            document.getElementById("pat-name").value = name;
            document.getElementById("pat-base-hr").value = hr;
            document.getElementById("pat-base-hrv").value = hrv;
            document.getElementById("pat-base-spo2").value = spo2;
            document.getElementById("pat-base-temp").value = temp;
            
            // Apply profile immediately
            applyPatientProfile();
        });
    }
    
    // Reset dropdown selection to custom when manual inputs are changed
    ["pat-name", "pat-base-hr", "pat-base-hrv", "pat-base-spo2", "pat-base-temp"].forEach(id => {
        const el = document.getElementById(id);
        if (el) {
            el.addEventListener("input", () => {
                const sel = document.getElementById("pat-preset");
                if (sel) sel.value = "";
            });
        }
    });
    
    // BLE Connect Button
    const bleConnectBtn = document.getElementById("btn-ble-connect");
    if (bleConnectBtn) {
        bleConnectBtn.addEventListener("click", toggleBleConnection);
    }
    
    // Clear Logs
    document.getElementById("btn-clear-logs").addEventListener("click", () => {
        const container = document.getElementById("log-container");
        container.innerHTML = "";
    });
}

// --- BLE WEARABLE CONNECTION ENGINE ---
async function toggleBleConnection() {
    if (bleDevice && bleDevice.gatt.connected) {
        disconnectBleDevice();
    } else {
        await connectBleDevice();
    }
}

async function connectBleDevice() {
    if (!navigator.bluetooth) {
        logMessage("Web Bluetooth is not supported in this browser. Try Chrome/Edge over localhost/HTTPS.", "warn");
        alert("Web Bluetooth API is not supported in your browser. Bluetooth integration requires Chrome, Edge, or Opera, running on localhost or a secure HTTPS context.");
        return;
    }
    
    try {
        logMessage("Web Bluetooth scan requested. Awaiting device authorization...", "info");
        const device = await navigator.bluetooth.requestDevice({
            filters: [{ services: ['heart_rate'] }]
        });
        
        logMessage(`Connecting to GATT server on ${device.name}...`, "info");
        const server = await device.gatt.connect();
        
        logMessage("Retrieving GATT Heart Rate service...", "info");
        const service = await server.getPrimaryService('heart_rate');
        
        logMessage("Accessing Heart Rate Measurement characteristic...", "info");
        const characteristic = await service.getCharacteristic('heart_rate_measurement');
        
        bleDevice = device;
        bleCharacteristic = characteristic;
        
        characteristic.addEventListener('characteristicvaluechanged', handleBleHeartRate);
        await characteristic.startNotifications();
        
        // Update UI
        document.getElementById("wearable-status").innerText = "CONNECTED (BLE)";
        document.getElementById("wearable-status").className = "val text-green font-semibold";
        
        const btn = document.getElementById("btn-ble-connect");
        btn.innerText = "🔌 Disconnect BLE Device";
        btn.classList.add("ble-connected");
        
        device.addEventListener('gattserverdisconnected', onBleDisconnected);
        
        logMessage(`BLE Wearable connected: ${device.name}. Real-time physiological sync active.`, "info");
    } catch (error) {
        if (error.name === 'NotFoundError') {
            logMessage("Bluetooth scan canceled by user.", "info");
        } else {
            logMessage(`BLE connection error: ${error.message || error}`, "warn");
            console.error("BLE connection error:", error);
        }
    }
}

function disconnectBleDevice() {
    if (bleDevice && bleDevice.gatt.connected) {
        logMessage("Terminating BLE GATT server session...", "info");
        bleDevice.gatt.disconnect();
    }
}

function onBleDisconnected(event) {
    const device = event.target;
    logMessage(`BLE Wearable device disconnected: ${device.name}`, "warn");
    
    // Reset UI
    document.getElementById("wearable-status").innerText = "CONNECTED";
    document.getElementById("wearable-status").className = "val text-green";
    
    const btn = document.getElementById("btn-ble-connect");
    btn.innerText = "🔌 Connect BLE Wearable";
    btn.classList.remove("ble-connected");
    
    bleDevice = null;
    bleCharacteristic = null;
}

function handleBleHeartRate(event) {
    const value = event.target.value;
    const flags = value.getUint8(0);
    const rate16Bits = flags & 0x01;
    let heartRate;
    if (rate16Bits) {
        heartRate = value.getUint16(1, true);
    } else {
        heartRate = value.getUint8(1);
    }
    
    // Feed the real BLE heart rate into the system target HR
    targetVitals.hr = heartRate;
    userBaseHr = heartRate;
    
    // Update baseline form field for feedback
    const baseHrField = document.getElementById("pat-base-hr");
    if (baseHrField) {
        baseHrField.value = heartRate;
    }
}

function togglePatientSettings() {
    const panel = document.getElementById("patient-settings-panel");
    const chevron = document.getElementById("settings-chevron");
    if (panel.classList.contains("collapsed")) {
        panel.classList.remove("collapsed");
        chevron.style.transform = "rotate(180deg)";
    } else {
        panel.classList.add("collapsed");
        chevron.style.transform = "rotate(0deg)";
    }
}

function applyPatientProfile() {
    const nameInput = document.getElementById("pat-name").value.trim();
    const hrInput = parseInt(document.getElementById("pat-base-hr").value);
    const hrvInput = parseInt(document.getElementById("pat-base-hrv").value);
    const spo2Input = parseFloat(document.getElementById("pat-base-spo2").value);
    const tempInput = parseFloat(document.getElementById("pat-base-temp").value);
    
    if (nameInput) userPatientId = nameInput;
    if (!isNaN(hrInput)) userBaseHr = Math.min(Math.max(hrInput, 40), 120);
    if (!isNaN(hrvInput)) userBaseHrv = Math.min(Math.max(hrvInput, 5), 100);
    if (!isNaN(spo2Input)) userBaseSpo2 = Math.min(Math.max(spo2Input, 80), 100);
    if (!isNaN(tempInput)) userBaseTemp = Math.min(Math.max(tempInput, 35), 39);
    
    // Update UI elements
    const labelEl = document.getElementById("watch-patient-id");
    if (labelEl) labelEl.innerText = `PATIENT ${userPatientId.toUpperCase()}`;
    
    // Re-evaluate target vitals for the current state (forcing refresh)
    changeState(currentState, true);
    
    logMessage(`Profile applied: ${userPatientId} (Resting HR: ${userBaseHr} bpm, HRV: ${userBaseHrv} ms, SpO2: ${userBaseSpo2}%, Temp: ${userBaseTemp}°C)`, "info");
}

// --- STATE TRANSITION LOGIC ---
// --- STATE TRANSITION LOGIC ---
function changeState(state, force = false) {
    if (state === currentState && !force) return;
    
    currentState = state;
    if (!force) {
        logMessage(`Simulation state shifted to: ${state.toUpperCase().replace("_", " ")}`, "info");
    }
    
    // Update target vitals depending on state relative to user base
    switch (state) {
        case "Normal":
            targetVitals.hr = userBaseHr;
            targetVitals.hrv = userBaseHrv;
            targetVitals.spo2 = userBaseSpo2;
            targetVitals.temp = userBaseTemp;
            targetVitals.st = 0.01;
            targetVitals.ptt = 240;
            targetVitals.activity = 0.04;
            break;
        case "Exercise":
            targetVitals.hr = userBaseHr + 75;
            targetVitals.hrv = Math.max(6, userBaseHrv - 27);
            targetVitals.spo2 = Math.min(100, userBaseSpo2 + 0.8);
            targetVitals.temp = userBaseTemp + 0.8;
            targetVitals.st = 0.01;
            targetVitals.ptt = 160;
            targetVitals.activity = 1.35;
            break;
        case "Arrhythmia":
            targetVitals.hr = userBaseHr + 26;
            targetVitals.hrv = userBaseHrv + 83; // Very high HRV variance (irregularity)
            targetVitals.spo2 = userBaseSpo2 - 1.6;
            targetVitals.temp = userBaseTemp - 0.1;
            targetVitals.st = 0.02;
            targetVitals.ptt = 225;
            targetVitals.activity = 0.05;
            break;
        case "Myocardial_Infarction":
            targetVitals.hr = userBaseHr + 38;
            targetVitals.hrv = Math.max(6, userBaseHrv - 27); // Rigid HR
            targetVitals.spo2 = userBaseSpo2 - 4.9;
            targetVitals.temp = userBaseTemp + 0.5;
            targetVitals.st = 0.28; // Elevated ST segment
            targetVitals.ptt = 215;
            targetVitals.activity = 0.03;
            break;
        case "Hypoxia":
            targetVitals.hr = userBaseHr + 18;
            targetVitals.hrv = userBaseHrv - 5;
            targetVitals.spo2 = Math.max(60, userBaseSpo2 - 15.9); // Critical oxygen drop
            targetVitals.temp = userBaseTemp - 0.4;
            targetVitals.st = 0.01;
            targetVitals.ptt = 235;
            targetVitals.activity = 0.04;
            break;
        case "Stress":
            targetVitals.hr = userBaseHr + 42;
            targetVitals.hrv = Math.max(8, userBaseHrv - 21);
            targetVitals.spo2 = userBaseSpo2 - 1.0;
            targetVitals.temp = userBaseTemp + 0.3;
            targetVitals.st = 0.01;
            targetVitals.ptt = 175;
            targetVitals.activity = 0.09; // Small fidgets
            break;
    }
}

// --- PHYSIOLOGY & AI FUSION SIMULATION LOOP ---
function updatePhysiology() {
    // 1. Interpolate current vitals towards target vitals
    const rate = 0.04; // interpolation speed
    vitals.hr += (targetVitals.hr - vitals.hr) * rate;
    vitals.hrv += (targetVitals.hrv - vitals.hrv) * rate;
    vitals.spo2 += (targetVitals.spo2 - vitals.spo2) * rate;
    vitals.temp += (targetVitals.temp - vitals.temp) * rate;
    vitals.st += (targetVitals.st - vitals.st) * rate;
    vitals.ptt += (targetVitals.ptt - vitals.ptt) * rate;
    vitals.activity += (targetVitals.activity - vitals.activity) * rate;
    
    // Add micro-oscillations to vital numbers for realism
    const displayHr = Math.round(vitals.hr + (Math.random() - 0.5) * 1.5);
    const displayHrv = Math.round(vitals.hrv + (Math.random() - 0.5) * 2);
    const displaySpo2 = (vitals.spo2 + (Math.random() - 0.5) * 0.2).toFixed(1);
    const displayTemp = (vitals.temp + (Math.random() - 0.5) * 0.05).toFixed(1);
    
    // Update dashboard labels
    document.getElementById("val-hr").innerText = displayHr;
    document.getElementById("val-hrv").innerText = displayHrv;
    document.getElementById("val-spo2").innerText = displaySpo2;
    document.getElementById("val-temp").innerText = displayTemp;
    
    // Watch emulator sync
    document.getElementById("watch-hr-val").innerText = displayHr;
    document.getElementById("watch-spo2-val").innerText = Math.round(displaySpo2) + "%";
    document.getElementById("watch-temp-val").innerText = displayTemp + "°";
    
    // 2. Perform Bio-Signal Fusion & Prediction Logic
    runSensorFusion();
}

function runSensorFusion() {
    // Calculate simulated neural network softmax outputs based on rules mimicking actual models
    let rawScores = {
        Normal: 0,
        Exercise: 0,
        Arrhythmia: 0,
        Myocardial_Infarction: 0,
        Hypoxia: 0,
        Stress: 0
    };
    
    // Rules
    // Normal base
    rawScores.Normal = 6.0 - Math.abs(vitals.hr - 70)/10 - Math.abs(vitals.spo2 - 98)*2 - vitals.activity*5 - vitals.st*20;
    
    // Exercise: high activity, elevated HR, normal SpO2
    if (vitals.activity > 0.4) {
        rawScores.Exercise = 3.0 + (vitals.activity * 6) + (vitals.hr - 100)/20 - Math.abs(vitals.spo2 - 99)*2;
    } else {
        rawScores.Exercise = -5.0;
    }
    
    // Arrhythmia: high HRV, normal/elevated HR, low activity
    rawScores.Arrhythmia = (vitals.hrv - 40)/12 - vitals.activity*4 - vitals.st*10;
    
    // Myocardial Infarction: ST elevation, low HRV, elevated HR, rest
    rawScores.Myocardial_Infarction = (vitals.st * 30) - (vitals.hrv / 15) + (vitals.hr - 80)/20 - vitals.activity*6;
    
    // Hypoxia: low SpO2
    rawScores.Hypoxia = (95.0 - vitals.spo2) * 2 - vitals.activity*2;
    
    // Stress: elevated HR, low HRV, rest
    rawScores.Stress = (vitals.hr - 85)/10 - (vitals.hrv / 10) - vitals.activity*8 - vitals.st*10;
    
    // Apply softmax exponentiation
    let exps = {};
    let sum = 0;
    Object.keys(rawScores).forEach(key => {
        exps[key] = Math.exp(rawScores[key]);
        sum += exps[key];
    });
    
    // Apply probabilities
    Object.keys(rawScores).forEach(key => {
        targetProbabilities[key] = exps[key] / sum;
    });
    
    // Smoothly interpolate probabilities
    const rate = 0.08;
    Object.keys(probabilities).forEach(key => {
        probabilities[key] += (targetProbabilities[key] - probabilities[key]) * rate;
        
        // Update bar lengths and labels
        const pct = Math.round(probabilities[key] * 100);
        document.getElementById(`prob-${key.toLowerCase()}`).innerText = pct + "%";
        document.getElementById(`pbar-${key.toLowerCase()}`).style.width = pct + "%";
    });
    
    // Determine Risk Level & Badge Alert
    let newRiskLevel = "LOW";
    let score = 0; // 0 to 100
    
    if (probabilities.Normal > 0.7 || probabilities.Exercise > 0.7) {
        newRiskLevel = "LOW";
        score = (1 - Math.max(probabilities.Normal, probabilities.Exercise)) * 30 + 5;
    } else if (probabilities.Stress > 0.5) {
        newRiskLevel = "MODERATE";
        score = 35 + probabilities.Stress * 20;
    } else if (probabilities.Arrhythmia > 0.4) {
        newRiskLevel = "HIGH";
        score = 55 + probabilities.Arrhythmia * 20;
    } else if (probabilities.Hypoxia > 0.4 || probabilities.Myocardial_Infarction > 0.4) {
        newRiskLevel = "CRITICAL";
        score = 75 + Math.max(probabilities.Hypoxia, probabilities.Myocardial_Infarction) * 24;
    } else {
        // Tie/mixed scenarios
        newRiskLevel = "MODERATE";
        score = 45;
    }
    
    // Risk UI Updates
    const riskBadge = document.getElementById("risk-badge");
    const riskProgress = document.getElementById("risk-progress");
    const statusDot = document.querySelector(".pulse-indicator");
    
    riskBadge.innerText = newRiskLevel;
    riskBadge.className = "risk-label";
    riskProgress.className = "progress-bar-fill";
    statusDot.className = "pulse-indicator";
    
    if (newRiskLevel === "LOW") {
        riskBadge.classList.add("label-low");
        riskProgress.classList.add("progress-low");
        statusDot.classList.add("status-ok");
    } else if (newRiskLevel === "MODERATE") {
        riskBadge.classList.add("label-mod");
        riskProgress.classList.add("progress-mod");
        statusDot.classList.add("status-warn");
    } else if (newRiskLevel === "HIGH") {
        riskBadge.classList.add("label-high");
        riskProgress.classList.add("progress-high");
        statusDot.classList.add("status-warn");
    } else {
        riskBadge.classList.add("label-crit");
        riskProgress.classList.add("progress-high");
        statusDot.classList.add("status-crit");
    }
    
    riskProgress.style.width = score + "%";
    
    if (newRiskLevel !== riskLevel) {
        logMessage(`AI Alert: Overall patient cardiac risk level shifted to ${newRiskLevel}!`, newRiskLevel === "CRITICAL" ? "crit" : (newRiskLevel === "HIGH" ? "warn" : "info"));
        riskLevel = newRiskLevel;
    }
    
    // 3. Dynamic Feature Weights (SHAP Importances) based on prediction state
    calculateShapWeights();
}

function calculateShapWeights() {
    // Depending on what is currently dominant, adjust relative importance bars
    if (currentState === "Normal") {
        targetWeights.hr = 15; targetWeights.hrv = 15; targetWeights.st = 15; targetWeights.ptt = 15; targetWeights.spo2 = 15; targetWeights.acc = 25;
    } else if (currentState === "Exercise") {
        targetWeights.hr = 10; targetWeights.hrv = 8; targetWeights.st = 5; targetWeights.ptt = 12; targetWeights.spo2 = 10; targetWeights.acc = 55;
    } else if (currentState === "Arrhythmia") {
        targetWeights.hr = 12; targetWeights.hrv = 55; targetWeights.st = 8; targetWeights.ptt = 10; targetWeights.spo2 = 8; targetWeights.acc = 7;
    } else if (currentState === "Myocardial_Infarction") {
        targetWeights.hr = 10; targetWeights.hrv = 12; targetWeights.st = 55; targetWeights.ptt = 10; targetWeights.spo2 = 8; targetWeights.acc = 5;
    } else if (currentState === "Hypoxia") {
        targetWeights.hr = 10; targetWeights.hrv = 8; targetWeights.st = 5; targetWeights.ptt = 8; targetWeights.spo2 = 62; targetWeights.acc = 7;
    } else if (currentState === "Stress") {
        targetWeights.hr = 45; targetWeights.hrv = 18; targetWeights.st = 5; targetWeights.ptt = 15; targetWeights.spo2 = 10; targetWeights.acc = 7;
    }
    
    const rate = 0.06;
    Object.keys(shapWeights).forEach(key => {
        shapWeights[key] += (targetWeights[key] - shapWeights[key]) * rate;
        document.getElementById(`w-val-${key}`).innerText = Math.round(shapWeights[key]) + "%";
        document.getElementById(`w-bar-${key}`).style.width = Math.round(shapWeights[key]) + "%";
    });
}

// --- SIGNAL WAVEFORM GENERATOR (RUNS IN RENDER LOOP) ---
function generateSignals() {
    sampleTime += dt;
    
    // Frequency corresponding to Heart Rate
    const hrHz = vitals.hr / 60.0;
    
    // Heartbeat cycle duration
    const beatDuration = 1.0 / hrHz;
    
    // Update cycle phase
    phase += (2 * Math.PI) * hrHz * dt;
    
    // Trigger beat when cycle completes 2*PI
    if (phase >= 2 * Math.PI) {
        phase -= 2 * Math.PI;
        triggerHeartbeatBeep();
    }
    
    // 1. Synthesize ECG amplitude
    let rawEcg = 0.0;
    
    // Gaussian components based on phase theta (runs from -pi to +pi)
    const theta = phase - Math.PI; // center phase around 0
    
    // Model ECG Waves (P, Q, R, S, T)
    const pWidth = 0.12, pPos = -1.8, pAmp = currentState === "Arrhythmia" ? 0.0 : 0.08;
    const qWidth = 0.05, qPos = -0.6, qAmp = -0.12;
    const rWidth = 0.06, rPos = 0.0,  rAmp = 1.1;
    const sWidth = 0.06, sPos = 0.4,  sAmp = -0.28;
    
    // T-wave is modified in Myocardial Infarction (ST elevation)
    let tWidth = 0.22, tPos = 1.6, tAmp = 0.25;
    if (currentState === "Myocardial_Infarction") {
        tAmp = 0.45;
        tWidth = 0.3;
        tPos = 1.4;
    }
    
    // Compute sum of Gaussians
    rawEcg += pAmp * Math.exp(-Math.pow(theta - pPos, 2) / (2 * Math.pow(pWidth, 2)));
    rawEcg += qAmp * Math.exp(-Math.pow(theta - qPos, 2) / (2 * Math.pow(qWidth, 2)));
    rawEcg += rAmp * Math.exp(-Math.pow(theta - rPos, 2) / (2 * Math.pow(rWidth, 2)));
    rawEcg += sAmp * Math.exp(-Math.pow(theta - sPos, 2) / (2 * Math.pow(sWidth, 2)));
    rawEcg += tAmp * Math.exp(-Math.pow(theta - tPos, 2) / (2 * Math.pow(tWidth, 2)));
    
    // Add ST Elevation baseline shift
    if (currentState === "Myocardial_Infarction" && theta > 0.2 && theta < 1.0) {
        rawEcg += 0.22; // ST Segment elevation baseline offset
    }
    
    // Add Sensor Noise
    rawEcg += (Math.random() - 0.5) * sensorNoiseLevel * 0.4;
    
    // 2. Synthesize PPG amplitude
    let rawPpg = 0.0;
    
    // PPG is optical pulse wave delayed by Pulse Transit Time (PTT)
    // Shift the phase to simulate transit latency
    const pttSamples = (vitals.ptt / 1000.0) * samplingRate;
    const pttPhaseShift = (pttSamples / maxBufferSize) * 2 * Math.PI;
    const ppgPhase = (phase - pttPhaseShift + 2 * Math.PI) % (2 * Math.PI);
    
    // PPG Systolic peak + Diastolic reflection
    const sysPos = 1.0, sysWidth = 0.45, sysAmp = 0.75;
    const diaPos = 2.1, diaWidth = 0.55, diaAmp = currentState === "Hypoxia" ? 0.12 : 0.28;
    
    rawPpg += sysAmp * Math.exp(-Math.pow(ppgPhase - sysPos, 2) / (2 * Math.pow(sysWidth, 2)));
    rawPpg += diaAmp * Math.exp(-Math.pow(ppgPhase - diaPos, 2) / (2 * Math.pow(diaWidth, 2)));
    
    // Respiratory modulation (PPG amplitude drifts slightly with breathing frequency ~ 0.25 Hz)
    const respMod = 1.0 + 0.08 * Math.sin(2 * Math.PI * 0.25 * sampleTime);
    rawPpg *= respMod;
    
    // Add Sensor Noise
    rawPpg += (Math.random() - 0.5) * sensorNoiseLevel * 0.12;
    
    // 3. Synthesize Accelerometer (X, Y, Z)
    let rawAcc = { x: 0, y: 0.98, z: 0 };
    if (currentState === "Exercise") {
        // Vigorous exercise movement (periodic 2.2Hz running steps)
        const runFreq = 2.2;
        rawAcc.x = 0.15 * Math.sin(2 * Math.PI * runFreq * sampleTime) + (Math.random() - 0.5) * 0.2;
        rawAcc.y = 0.98 + 0.65 * Math.sin(2 * Math.PI * runFreq * sampleTime) + (Math.random() - 0.5) * 0.35;
        rawAcc.z = 0.3 * Math.sin(2 * Math.PI * runFreq * sampleTime + Math.PI/3) + (Math.random() - 0.5) * 0.2;
    } else if (currentState === "Stress") {
        // Minor fidgeting tremors (low-amplitude higher frequency)
        rawAcc.x = (Math.random() - 0.5) * 0.06;
        rawAcc.y = 0.98 + (Math.random() - 0.5) * 0.06;
        rawAcc.z = (Math.random() - 0.5) * 0.06;
    } else {
        // Stable rest
        rawAcc.x = (Math.random() - 0.5) * 0.015;
        rawAcc.y = 0.98 + (Math.random() - 0.5) * 0.015;
        rawAcc.z = (Math.random() - 0.5) * 0.015;
    }
    
    // Append to scroll buffers
    ecgBuffer.push(rawEcg);
    ppgBuffer.push(rawPpg);
    accBuffer.push(rawAcc);
    
    if (ecgBuffer.length > maxBufferSize) ecgBuffer.shift();
    if (ppgBuffer.length > maxBufferSize) ppgBuffer.shift();
    if (accBuffer.length > maxBufferSize) accBuffer.shift();
    
    // Live text labels update
    document.getElementById("ecg-value").innerText = rawEcg.toFixed(2) + " mV";
    document.getElementById("ppg-value").innerText = rawPpg.toFixed(2) + " V";
    const totalAcc = Math.sqrt(rawAcc.x**2 + rawAcc.y**2 + rawAcc.z**2);
    document.getElementById("acc-value").innerText = `|a|: ${totalAcc.toFixed(2)}g`;
}

// --- HEARTBEAT AUDIO SYNTHESIZER ---
function triggerHeartbeatBeep() {
    if (!audioEnabled || !audioCtx) return;
    
    try {
        const osc = audioCtx.createOscillator();
        const gainNode = audioCtx.createGain();
        
        osc.type = "sine";
        // Low pitch medical "beep" tone (280 Hz)
        osc.frequency.setValueAtTime(280, audioCtx.currentTime);
        
        // Fast decay envelope
        gainNode.gain.setValueAtTime(0.08, audioCtx.currentTime);
        gainNode.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.08);
        
        osc.connect(gainNode);
        gainNode.connect(audioCtx.destination);
        
        osc.start();
        osc.stop(audioCtx.currentTime + 0.08);
    } catch (e) {
        console.error("Audio synth error:", e);
    }
}

// --- RENDER LOOP (ANIMATION CANVASSES) ---
function renderLoop() {
    // Generate new sample data points (generate 3 points per frame to speed up scroll rate slightly)
    for (let k = 0; k < 4; k++) {
        generateSignals();
    }
    
    drawOscilloscope(ecgCanvas, ecgCtx, ecgBuffer, "hsl(185, 100%, 48%)", "ECG Grid");
    drawOscilloscope(ppgCanvas, ppgCtx, ppgBuffer, "hsl(275, 85%, 64%)", "PPG Grid");
    drawAccOscilloscope(accCanvas, accCtx, accBuffer);
    
    requestAnimationFrame(renderLoop);
}

function drawOscilloscope(canvas, ctx, buffer, color, gridType) {
    const w = canvas.width;
    const h = canvas.height;
    
    ctx.fillStyle = "#090d1a";
    ctx.fillRect(0, 0, w, h);
    
    // Draw medical graph gridlines
    drawGrid(ctx, w, h);
    
    // Draw Waveform Line
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.shadowBlur = 8;
    ctx.shadowColor = color;
    
    ctx.beginPath();
    
    const step = w / maxBufferSize;
    for (let i = 0; i < buffer.length; i++) {
        const x = i * step;
        
        // Normalize signals to fit height
        let valNorm = buffer[i];
        if (gridType === "ECG Grid") {
            // ECG scale (roughly -0.4 to 1.5)
            valNorm = (valNorm + 0.4) / 1.9;
        } else {
            // PPG scale (roughly 0 to 1.1)
            valNorm = valNorm / 1.1;
        }
        
        // invert Y axis coordinate
        const y = h - (valNorm * (h * 0.7) + (h * 0.15));
        
        if (i === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    }
    ctx.stroke();
    ctx.shadowBlur = 0; // reset shadow
}

function drawAccOscilloscope(canvas, ctx, buffer) {
    const w = canvas.width;
    const h = canvas.height;
    
    ctx.fillStyle = "#090d1a";
    ctx.fillRect(0, 0, w, h);
    
    drawGrid(ctx, w, h);
    
    const step = w / maxBufferSize;
    const colors = {
        x: "hsl(205, 90%, 50%)", // Blue
        y: "hsl(38, 92%, 50%)",  // Yellow/Orange
        z: "hsl(354, 90%, 54%)"   // Red
    };
    
    // Draw X, Y, Z lines
    ["x", "y", "z"].forEach(axis => {
        ctx.strokeStyle = colors[axis];
        ctx.lineWidth = 1.5;
        ctx.shadowBlur = 2;
        ctx.shadowColor = colors[axis];
        ctx.beginPath();
        
        for (let i = 0; i < buffer.length; i++) {
            const x = i * step;
            let val = buffer[i][axis];
            
            // ACC scale: center around 0. Y has gravity (0.98). Let's fit -1.5g to 2.5g
            const valNorm = (val + 1.2) / 3.7;
            const y = h - (valNorm * (h * 0.75) + (h * 0.1));
            
            if (i === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
        }
        ctx.stroke();
    });
    
    // Draw baseline label
    ctx.shadowBlur = 0;
    ctx.fillStyle = "rgba(255, 255, 255, 0.2)";
    ctx.font = "8px Space Grotesk";
    ctx.fillText("X-axis", 10, 15);
    ctx.fillStyle = colors.x; ctx.fillRect(45, 9, 8, 5);
    
    ctx.fillStyle = "rgba(255, 255, 255, 0.2)";
    ctx.fillText("Y-axis", 65, 15);
    ctx.fillStyle = colors.y; ctx.fillRect(100, 9, 8, 5);
    
    ctx.fillStyle = "rgba(255, 255, 255, 0.2)";
    ctx.fillText("Z-axis", 120, 15);
    ctx.fillStyle = colors.z; ctx.fillRect(155, 9, 8, 5);
}

function drawGrid(ctx, w, h) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.035)";
    ctx.lineWidth = 0.5;
    
    // Draw vertical lines
    const gridSpacing = 20;
    for (let x = 0; x < w; x += gridSpacing) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
    }
    
    // Draw horizontal lines
    for (let y = 0; y < h; y += gridSpacing) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
    }
    
    // Draw center cross baseline
    ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
}

// --- UTILITY LOGGING ---
function logMessage(text, type = "info") {
    const logContainer = document.getElementById("log-container");
    if (!logContainer) return;
    
    const now = new Date();
    const timeStr = `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}:${String(now.getSeconds()).padStart(2, '0')}`;
    
    const item = document.createElement("div");
    item.className = `log-item log-${type}`;
    item.innerText = `[${timeStr}] ${text}`;
    
    logContainer.appendChild(item);
    
    // Auto-scroll
    logContainer.scrollTop = logContainer.scrollHeight;
}
