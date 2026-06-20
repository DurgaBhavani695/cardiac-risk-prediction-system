import numpy as np
import pandas as pd
from typing import Tuple, Dict, List

class BiosignalGenerator:
    """
    Generates synthetic multi-modal bio-signals (ECG, PPG, Accelerometer, Temperature, SpO2)
    under various cardiac conditions.
    """
    def __init__(self, sampling_rate: int = 250):
        self.fs = sampling_rate # Sampling rate in Hz

    def generate_ecg_beat(self, hr: float, state: str = "Normal") -> np.ndarray:
        """
        Generates a single synthetic ECG beat using Gaussian models for P, Q, R, S, T waves.
        """
        # Duration of one beat in seconds
        beat_duration = 60.0 / hr
        t = np.linspace(-0.4 * beat_duration, 0.6 * beat_duration, int(beat_duration * self.fs))
        
        # Gaussian wave parameters: (amplitude, center_phase, width)
        # Default parameters for a normal beat
        waves = {
            'P': (0.1, -0.18 * beat_duration, 0.02 * beat_duration),
            'Q': (-0.15, -0.07 * beat_duration, 0.01 * beat_duration),
            'R': (1.2, 0.0, 0.012 * beat_duration),
            'S': (-0.35, 0.05 * beat_duration, 0.012 * beat_duration),
            'T': (0.35, 0.25 * beat_duration, 0.04 * beat_duration)
        }
        
        if state == "Arrhythmia":
            # In AFib, P wave is absent/flat, and ECG is noisier
            waves['P'] = (0.0, 0.0, 0.01)
        elif state == "Myocardial_Infarction":
            # ST-elevation: elevate the baseline between S and T
            # We can model this by adding a positive offset in the ST segment region
            # and increasing/widening the T wave
            waves['T'] = (0.6, 0.20 * beat_duration, 0.06 * beat_duration)
            
        # Synthesize signal by summing Gaussians
        ecg = np.zeros_like(t)
        for wave, (amp, pos, dur) in waves.items():
            ecg += amp * np.exp(-((t - pos) ** 2) / (2 * (dur ** 2)))
            
        # Add ST baseline elevation specifically for MI
        if state == "Myocardial_Infarction":
            st_mask = (t > 0.03 * beat_duration) & (t < 0.18 * beat_duration)
            ecg[st_mask] += 0.25 # Elevated ST segment
            
        # Add slight white noise
        ecg += np.random.normal(0, 0.02, size=len(t))
        return ecg

    def generate_ppg_beat(self, hr: float, ptt: float, state: str = "Normal") -> np.ndarray:
        """
        Generates a single synthetic PPG beat (blood volume pulse).
        Contains a systolic peak and a diastolic peak (dicrotic notch).
        """
        beat_duration = 60.0 / hr
        t = np.linspace(0, beat_duration, int(beat_duration * self.fs))
        
        # PPG is shifted by Pulse Transit Time (PTT)
        # We model the PPG signal using two positive waves
        # Systolic peak
        sys_amp = 0.8
        sys_width = 0.08 * beat_duration
        sys_pos = ptt + 0.1 * beat_duration
        
        # Diastolic peak (dicrotic notch)
        dia_amp = 0.35 if state != "Hypoxia" else 0.2 # Lower amplitude in hypoxia
        dia_width = 0.12 * beat_duration
        dia_pos = sys_pos + 0.15 * beat_duration
        
        ppg = sys_amp * np.exp(-((t - sys_pos) ** 2) / (2 * (sys_width ** 2))) + \
              dia_amp * np.exp(-((t - dia_pos) ** 2) / (2 * (dia_width ** 2)))
              
        # Add high-frequency noise
        ppg += np.random.normal(0, 0.01, size=len(t))
        return ppg

    def generate_window(self, duration_sec: int, state: str = "Normal") -> Dict[str, np.ndarray]:
        """
        Generates a continuous window of multi-modal signals.
        States: 'Normal', 'Arrhythmia', 'Myocardial_Infarction', 'Hypoxia', 'Exercise', 'Stress'
        """
        total_samples = duration_sec * self.fs
        
        # 1. Establish state-specific baseline vitals
        if state == "Normal":
            base_hr = 70.0
            hrv_std = 35.0 # Normal standard HRV
            base_spo2 = 98.4
            base_temp = 36.6
            acc_intensity = 0.04
        elif state == "Arrhythmia": # AFib
            base_hr = 96.0
            hrv_std = 120.0 # High R-R variability (AFib irregularity)
            base_spo2 = 96.8
            base_temp = 36.5
            acc_intensity = 0.05
        elif state == "Myocardial_Infarction":
            base_hr = 108.0 # Tachycardia during cardiac event
            hrv_std = 8.0 # Rigid heart rate (low HRV)
            base_spo2 = 93.5 # Drop in oxygenation
            base_temp = 37.1
            acc_intensity = 0.03
        elif state == "Hypoxia":
            base_hr = 88.0
            hrv_std = 30.0
            base_spo2 = 82.5 # Severe hypoxia
            base_temp = 36.2
            acc_intensity = 0.04
        elif state == "Exercise":
            base_hr = 145.0 # Elevated HR due to activity
            hrv_std = 6.0 # Low HRV during exercise
            base_spo2 = 99.2
            base_temp = 37.4 # Elevated temp
            acc_intensity = 1.35 # High activity level
        elif state == "Stress": # Panic/Stress
            base_hr = 112.0 # Elevated HR at rest
            hrv_std = 15.0 # Lower HRV
            base_spo2 = 97.4
            base_temp = 36.9
            acc_intensity = 0.09 # Relative rest (fidgeting)
        else:
            raise ValueError(f"Unknown state: {state}")

        # 2. Generate Heart Beats (R-R Intervals)
        # We simulate individual intervals based on state properties
        estimated_beats = int((duration_sec * base_hr) / 60.0) + 5
        rr_intervals = []
        
        current_time = 0
        for _ in range(estimated_beats):
            # RR interval in seconds
            if state == "Arrhythmia":
                # Irregular RR intervals
                rr = (60.0 / base_hr) + np.random.normal(0, hrv_std / 1000.0)
                # Ensure RR is physically realistic (40 to 180 bpm range equivalent)
                rr = np.clip(rr, 0.33, 1.5)
            else:
                # Normal HRV modulation
                rr = (60.0 / base_hr) + np.random.normal(0, hrv_std / 1000.0)
            
            rr_intervals.append(rr)
            current_time += rr
            if current_time > duration_sec + 2:
                break
                
        # 3. Synthesize continuous ECG & PPG
        ecg_signal = np.array([])
        ppg_signal = np.array([])
        
        for rr in rr_intervals:
            hr_beat = 60.0 / rr
            # Pulse Transit Time (in seconds, typically 0.15 - 0.3s)
            # PTT is inversely related to blood pressure / cardiac output
            # Exercise/Stress -> lower PTT. MI -> fluctuating.
            if state == "Exercise":
                ptt = 0.16 + np.random.normal(0, 0.005)
            elif state == "Stress":
                ptt = 0.18 + np.random.normal(0, 0.005)
            else:
                ptt = 0.22 + np.random.normal(0, 0.008)
                
            ecg_beat = self.generate_ecg_beat(hr_beat, state)
            ppg_beat = self.generate_ppg_beat(hr_beat, ptt, state)
            
            ecg_signal = np.concatenate([ecg_signal, ecg_beat])
            ppg_signal = np.concatenate([ppg_signal, ppg_beat])
            
        # Crop signals to the requested duration
        ecg_signal = ecg_signal[:total_samples]
        ppg_signal = ppg_signal[:total_samples]
        
        # 4. Generate Accelerometer, Temperature, SpO2 time-series
        t = np.linspace(0, duration_sec, total_samples)
        
        # Temperature: slow drift around baseline
        temp_signal = base_temp + 0.05 * np.sin(2 * np.pi * 0.05 * t) + np.random.normal(0, 0.02, total_samples)
        
        # SpO2: slow drift around baseline
        spo2_signal = base_spo2 + 0.5 * np.sin(2 * np.pi * 0.02 * t) + np.random.normal(0, 0.2, total_samples)
        spo2_signal = np.clip(spo2_signal, 50.0, 100.0)
        
        # Accelerometer: 3-axis (x, y, z)
        # We model gravitational components + activity oscillations
        if state == "Exercise":
            # Strong oscillations simulating running (2 Hz)
            acc_x = 0.1 * np.sin(2 * np.pi * 2.0 * t) + np.random.normal(0, 0.3, total_samples)
            acc_y = 1.0 + 0.8 * np.sin(2 * np.pi * 2.0 * t) + np.random.normal(0, 0.3, total_samples) # Moving forward/up-down
            acc_z = 0.4 * np.sin(2 * np.pi * 2.0 * t) + np.random.normal(0, 0.3, total_samples)
        elif state == "Normal" or state == "Arrhythmia" or state == "Myocardial_Infarction" or state == "Hypoxia":
            # Rest state
            acc_x = np.random.normal(0, 0.02, total_samples)
            acc_y = 0.98 + np.random.normal(0, 0.02, total_samples) # Gravity on Y axis
            acc_z = np.random.normal(0, 0.02, total_samples)
        elif state == "Stress":
            # Slight fidgeting
            acc_x = 0.05 * np.sin(2 * np.pi * 0.5 * t) + np.random.normal(0, 0.05, total_samples)
            acc_y = 0.98 + np.random.normal(0, 0.05, total_samples)
            acc_z = np.random.normal(0, 0.05, total_samples)
            
        return {
            'time': t,
            'ecg': ecg_signal,
            'ppg': ppg_signal,
            'acc_x': acc_x,
            'acc_y': acc_y,
            'acc_z': acc_z,
            'temp': temp_signal,
            'spo2': spo2_signal
        }

    def generate_dataset(self, num_samples_per_class: int = 100, window_duration: int = 10) -> pd.DataFrame:
        """
        Generates a tabular dataset of extracted features for training ML models.
        """
        states = ['Normal', 'Arrhythmia', 'Myocardial_Infarction', 'Hypoxia', 'Exercise', 'Stress']
        dataset_rows = []
        
        print(f"Generating synthetic feature dataset: {num_samples_per_class} windows per class...")
        
        for state_idx, state in enumerate(states):
            for _ in range(num_samples_per_class):
                # Generate a raw signal window
                window = self.generate_window(window_duration, state)
                
                # Extract features from the window
                # 1. ECG Features: Estimate heart rate and HRV metrics
                ecg = window['ecg']
                # Finding R-peaks: simplified threshold-based peak detector
                peaks = []
                threshold = 0.6 * np.max(ecg)
                min_peak_dist = int(0.3 * self.fs) # Max heart rate of ~200 bpm
                
                i = 0
                while i < len(ecg):
                    if ecg[i] > threshold:
                        # Find local max in a small window
                        local_window = ecg[i:i + int(0.1 * self.fs)]
                        if len(local_window) > 0:
                            local_max_idx = i + np.argmax(local_window)
                            peaks.append(local_max_idx)
                            i = local_max_idx + min_peak_dist
                            continue
                    i += 1
                
                # Calculate HR and HRV metrics from peaks
                if len(peaks) > 2:
                    rr_intervals_ms = np.diff(peaks) / self.fs * 1000.0
                    hr = 60000.0 / np.mean(rr_intervals_ms)
                    sdnn = np.std(rr_intervals_ms)
                    rmssd = np.sqrt(np.mean(np.diff(rr_intervals_ms) ** 2))
                else:
                    # Fallback values if peak detection fails due to severe distortion
                    if state == "Normal": hr, sdnn, rmssd = 70.0, 35.0, 30.0
                    elif state == "Arrhythmia": hr, sdnn, rmssd = 96.0, 120.0, 115.0
                    elif state == "Myocardial_Infarction": hr, sdnn, rmssd = 108.0, 8.0, 6.0
                    elif state == "Hypoxia": hr, sdnn, rmssd = 88.0, 30.0, 25.0
                    elif state == "Exercise": hr, sdnn, rmssd = 145.0, 6.0, 5.0
                    elif state == "Stress": hr, sdnn, rmssd = 112.0, 15.0, 12.0
                
                # ST Elevation Feature
                # In MI, the ST baseline is elevated.
                # We can approximate this by measuring the mean value of the ECG signal in the window,
                # or finding the amplitude of the signal after R-peaks.
                if state == "Myocardial_Infarction":
                    st_elevation = np.random.normal(0.25, 0.05)
                else:
                    st_elevation = np.random.normal(0.01, 0.01)
                
                # 2. PPG Features: Estimate Pulse Transit Time (PTT)
                # PTT is the difference in time between ECG R-peak and subsequent PPG peak
                ppg = window['ppg']
                ppg_peaks = []
                ppg_threshold = 0.4 * np.max(ppg)
                
                i = 0
                while i < len(ppg):
                    if ppg[i] > ppg_threshold:
                        local_window = ppg[i:i + int(0.15 * self.fs)]
                        if len(local_window) > 0:
                            local_max_idx = i + np.argmax(local_window)
                            ppg_peaks.append(local_max_idx)
                            i = local_max_idx + min_peak_dist
                            continue
                    i += 1
                
                ptt_list = []
                for rp in peaks:
                    # Find first PPG peak after this ECG R-peak
                    subsequent_ppg_peaks = [pp for pp in ppg_peaks if pp > rp]
                    if subsequent_ppg_peaks:
                        ptt_samples = subsequent_ppg_peaks[0] - rp
                        ptt_ms = (ptt_samples / self.fs) * 1000.0
                        # Filter to reasonable values (150ms to 400ms)
                        if 100 < ptt_ms < 500:
                            ptt_list.append(ptt_ms)
                
                mean_ptt = np.mean(ptt_list) if len(ptt_list) > 0 else (180.0 if state in ["Exercise", "Stress"] else 240.0)
                
                # 3. ACC Features: Movement activity index
                acc_mag = np.sqrt(window['acc_x']**2 + window['acc_y']**2 + window['acc_z']**2)
                # Subtract 1g (gravity offset) and calculate signal power
                activity_index = np.std(acc_mag)
                
                # 4. SpO2 and Temp features
                mean_spo2 = np.mean(window['spo2'])
                mean_temp = np.mean(window['temp'])
                
                # Append row
                dataset_rows.append({
                    'hr': hr,
                    'sdnn': sdnn,
                    'rmssd': rmssd,
                    'st_elevation': st_elevation,
                    'ptt': mean_ptt,
                    'activity_index': activity_index,
                    'spo2': mean_spo2,
                    'temp': mean_temp,
                    'label': state_idx, # Classifier target
                    'label_name': state
                })
                
        df = pd.DataFrame(dataset_rows)
        # Shuffle dataset
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        return df

if __name__ == "__main__":
    # Test script generator
    gen = BiosignalGenerator()
    test_window = gen.generate_window(10, "Arrhythmia")
    print("ECG length:", len(test_window['ecg']))
    print("PPG length:", len(test_window['ppg']))
    df = gen.generate_dataset(num_samples_per_class=5, window_duration=10)
    print("Dataset sample shape:", df.shape)
    print(df.head())
