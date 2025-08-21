import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import time
import math
from collections import deque
from scipy.stats import linregress, entropy
from scipy.signal import find_peaks, savgol_filter

# --- 원본 feature_extraction.py의 Helper 함수들 ---
def get_angle(landmarks, p1_idx, p2_idx, p3_idx):
    p1 = landmarks[p1_idx]
    p2 = landmarks[p2_idx]
    p3 = landmarks[p3_idx]
    v1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    v2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])
    
    cosine_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

class HandTappingAnalyzer:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False, max_num_hands=1,
            min_detection_confidence=0.7, min_tracking_confidence=0.5)
        self.mp_drawing = mp.solutions.drawing_utils
        self.start_time = None
        self.raw_data = []

    def process_frame(self, frame):
        if self.start_time is None: self.start_time = time.time()
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        current_time = time.time() - self.start_time
        
        angle = np.nan
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
            angle = get_angle(hand_landmarks.landmark, 
                              self.mp_hands.HandLandmark.THUMB_TIP, 
                              self.mp_hands.HandLandmark.THUMB_IP, 
                              self.mp_hands.HandLandmark.INDEX_FINGER_TIP)
            cv2.putText(frame, f"Angle: {angle:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        self.raw_data.append({'time': current_time, 'angle': angle})
        return frame
    
    def _calculate_feature_set(self, times, amplitudes, prefix):
        """주어진 데이터셋에 대한 특징 세트 계산 헬퍼 함수"""
        if len(times) < 2: return {}
        
        intervals = np.diff(times)
        valid_intervals = intervals[intervals > 1e-6]
        frequencies = 1 / valid_intervals if len(valid_intervals) > 0 else []

        features = {
            f'num_taps_{prefix}': len(times),
            f'frequency_mean_{prefix}': np.mean(frequencies) if len(frequencies) > 0 else 0,
            f'frequency_median_{prefix}': np.median(frequencies) if len(frequencies) > 0 else 0,
            f'frequency_stdev_{prefix}': np.std(frequencies) if len(frequencies) > 0 else 0,
            f'amplitude_mean_{prefix}': np.mean(amplitudes),
            f'amplitude_median_{prefix}': np.median(amplitudes),
            f'amplitude_stdev_{prefix}': np.std(amplitudes),
        }
        slope, _, r_value, _, _ = linregress(times, amplitudes)
        features[f'amplitude_decrement_slope_{prefix}'] = slope
        features[f'amplitude_decrement_r2_{prefix}'] = r_value**2
        return features

    def calculate_final_features(self):
        """2단계: 수집된 모든 데이터를 바탕으로 최종 특징들을 계산"""
        if len(self.raw_data) < 100:
            print("Warning: Not enough data for analysis.")
            return None

        df = pd.DataFrame(self.raw_data).interpolate().dropna()
        if df.empty: return None

        # --- 신호 전처리 로직 ---
        df['angle_denoised'] = savgol_filter(df['angle'], window_length=11, polyorder=3)

        peaks, _ = find_peaks(df['angle_denoised'], height=np.mean(df['angle_denoised']), distance=5)
        if len(peaks) < 5:
            print("Warning: Not enough tapping peaks detected for analysis.")
            return None
        start_trim_idx, end_trim_idx = peaks[0], peaks[-1]
        df_trimmed = df.iloc[start_trim_idx:end_trim_idx + 1].copy()

        # --- Denoised와 Trimmed 신호 각각에 대해 특징 계산 ---
        # Denoised 특징
        times_denoised = df['time'].iloc[peaks].values
        amps_denoised = df['angle_denoised'].iloc[peaks].values
        features_denoised = self._calculate_feature_set(times_denoised, amps_denoised, 'denoised')
        
        # Trimmed 특징
        peaks_trimmed, _ = find_peaks(df_trimmed['angle_denoised'], height=np.mean(df_trimmed['angle_denoised']), distance=5)
        times_trimmed = df_trimmed['time'].iloc[peaks_trimmed].values
        amps_trimmed = df_trimmed['angle_denoised'].iloc[peaks_trimmed].values
        features_trimmed = self._calculate_feature_set(times_trimmed, amps_trimmed, 'trimmed')
        
        final_features = {**features_denoised, **features_trimmed}
        final_features['duration'] = df['time'].iloc[-1]
        
        return final_features

    def save_results(self):
        final_features = self.calculate_final_features()
        if final_features:
            df_features = pd.DataFrame([final_features])
            output_filename = 'final_summary_features.csv'
            df_features.to_csv(output_filename, index=False)
            print("\n=== Final Analysis Results ===")
            print(df_features.T)
            print(f"\n✅ Final summary features saved to: {output_filename}")

def main():
    analyzer = HandTappingAnalyzer()
    
    # ⭐️ 카메라가 1번으로 잡히는 경우, 0을 1로 수정하세요.
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) 

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("=== Hand Tapping Feature Extraction (Full Logic Applied) ===")
    print("Instructions:")
    print("1. Perform finger tapping for at least 15 seconds.")
    print("2. Press 'q' to quit, analyze, and save results.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        processed_frame = analyzer.process_frame(frame)
        cv2.imshow('Hand Tapping Analysis', processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    
    print("\nAnalyzing collected data... please wait.")
    cap.release()
    cv2.destroyAllWindows()
    analyzer.save_results()

if __name__ == "__main__":
    main()