# eunghand_tap.py  (준비5초 + 실행15초 자동 타이머 버전)
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import time
from scipy.stats import linregress, entropy
from scipy.signal import find_peaks, savgol_filter

# --- 각도 계산(엄지-손목-검지 각도) 보조 함수 ---
def get_angle(landmarks, p1_idx, p2_idx, p3_idx):
    p1 = landmarks[p1_idx]
    p2 = landmarks[p2_idx]
    p3 = landmarks[p3_idx]
    v1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    v2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])

    denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0:
        return np.nan
    cosine_angle = np.dot(v1, v2) / denom
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

class HandTappingAnalyzer:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False, max_num_hands=1,
            min_detection_confidence=0.7, min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.start_time = None          # 기록 시작시각(실행 15초 구간의 0초)
        self.raw_data = []

    # -------------------------
    # 통계/신호처리 보조 함수들
    # -------------------------
    def _iqr(self, x):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0: return np.nan
        q1, q3 = np.percentile(x, [25, 75])
        return float(q3 - q1)

    def _series_stats(self, s, name):
        s = np.asarray(s, dtype=float)
        s = s[np.isfinite(s)]
        if s.size == 0:
            return {
                f'{name}_max': np.nan, f'{name}_mean': np.nan, f'{name}_median': np.nan,
                f'{name}_min': np.nan, f'{name}_stdev': np.nan, f'{name}_quartile_range': np.nan
            }
        return {
            f'{name}_max': float(np.max(s)),
            f'{name}_mean': float(np.mean(s)),
            f'{name}_median': float(np.median(s)),
            f'{name}_min': float(np.min(s)),
            f'{name}_stdev': float(np.std(s, ddof=0)),
            f'{name}_quartile_range': float(self._iqr(s)),
        }

    def _hist_entropy(self, values, bins=10):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0: return np.nan
        hist, _ = np.histogram(values, bins=bins, density=True)
        hist = hist[hist > 0]
        if hist.size == 0: return np.nan
        return float(entropy(hist))

    def _derivative(self, y, t):
        y = np.asarray(y, dtype=float)
        t = np.asarray(t, dtype=float)
        if y.size < 3 or t.size < 3:
            return np.array([]), np.array([])
        dy = np.gradient(y, t)
        ddy = np.gradient(dy, t)
        return dy, ddy

    def _tap_peaks_and_troughs(self, y, min_distance=5):
        y = np.asarray(y, dtype=float)
        if y.size < 5:
            return np.array([]), np.array([])
        peaks, _ = find_peaks(y, height=np.mean(y), distance=min_distance)
        if peaks.size < 2:
            return peaks, np.array([])
        troughs = []
        for i in range(peaks.size - 1):
            seg = y[peaks[i]:peaks[i+1]+1]
            if seg.size == 0: continue
            troughs.append(peaks[i] + int(np.argmin(seg)))
        return peaks, np.array(troughs, dtype=int)

    def _freeze_and_interruptions(self, t, speed_abs, peak_times):
        out = {'numFreeze': 0, 'numInterruptions': 0}
        t = np.asarray(t, dtype=float)
        s = np.asarray(speed_abs, dtype=float)
        # Freezing: 속도 하위 20% 구간이 0.3초 이상 지속되는 이벤트 수
        if t.size >= 2 and s.size >= 2:
            thr = np.percentile(s, 20)
            low = s < thr
            num_freeze, start = 0, None
            for i, flag in enumerate(low):
                if flag and start is None:
                    start = t[i]
                elif (not flag) and start is not None:
                    dur = t[i-1] - start
                    if dur >= 0.3: num_freeze += 1
                    start = None
            if start is not None and (t[-1] - start) >= 0.3:
                num_freeze += 1
            out['numFreeze'] = int(num_freeze)

        # Interruptions: inter-tap interval > median + 1.5*IQR
        peak_times = np.asarray(peak_times, dtype=float)
        if peak_times.size >= 2:
            iti = np.diff(peak_times)
            if iti.size:
                thr_int = np.median(iti) + 1.5 * self._iqr(iti)
                out['numInterruptions'] = int(np.sum(iti > thr_int))
        return out

    # -------------------------
    # 프레임 처리(좌표/각도 수집)
    # record=False(준비)일 때는 저장하지 않음, True(실행)일 때만 저장
    # -------------------------
    def process_frame(self, frame, record=False):
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        angle = np.nan
        wrist_x, wrist_y = np.nan, np.nan

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

            # 각도(엄지-손목-검지) — 화면에는 표시하지 않음(타이머만 표시)
            angle = get_angle(hand_landmarks.landmark, 
                              self.mp_hands.HandLandmark.THUMB_TIP, 
                              self.mp_hands.HandLandmark.WRIST, 
                              self.mp_hands.HandLandmark.INDEX_FINGER_TIP)

            # 손목 좌표(정규화)
            wrist = hand_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]
            wrist_x, wrist_y = float(wrist.x), float(wrist.y)

        # 실행 구간일 때만 데이터 저장
        if record:
            if self.start_time is None:
                self.start_time = time.time()
            current_time = time.time() - self.start_time
            self.raw_data.append({
                'time': current_time,
                'angle': angle,
                'wrist_x': wrist_x,
                'wrist_y': wrist_y
            })

        return frame

    # -------------------------
    # (기존 요약 지표) 피크 기반 간단 세트
    # -------------------------
    def _calculate_feature_set(self, times, amplitudes, prefix):
        if len(times) < 2: 
            return {}
        intervals = np.diff(times)
        valid_intervals = intervals[intervals > 1e-6]
        frequencies = 1 / valid_intervals if len(valid_intervals) > 0 else []

        features = {
            f'num_taps_{prefix}': len(times),
            f'frequency_mean_{prefix}': np.mean(frequencies) if len(frequencies) > 0 else np.nan,
            f'frequency_median_{prefix}': np.median(frequencies) if len(frequencies) > 0 else np.nan,
            f'frequency_stdev_{prefix}': np.std(frequencies) if len(frequencies) > 0 else np.nan,
            f'amplitude_mean_{prefix}': np.mean(amplitudes) if len(amplitudes) > 0 else np.nan,
            f'amplitude_median_{prefix}': np.median(amplitudes) if len(amplitudes) > 0 else np.nan,
            f'amplitude_stdev_{prefix}': np.std(amplitudes) if len(amplitudes) > 0 else np.nan,
        }
        try:
            slope, intercept, r_value, p, se = linregress(times, amplitudes)
            features[f'amplitude_decrement_slope_{prefix}'] = float(slope)
            features[f'amplitude_decrement_r2_{prefix}'] = float(r_value**2)
        except Exception:
            features[f'amplitude_decrement_slope_{prefix}'] = np.nan
            features[f'amplitude_decrement_r2_{prefix}'] = np.nan
        return features

    # -------------------------
    # 최종 특징 계산
    # -------------------------
    def calculate_final_features(self):
        if len(self.raw_data) < 100:
            print("Warning: Not enough data for analysis.")
            return None

        df = pd.DataFrame(self.raw_data).interpolate().dropna(subset=['time', 'angle'])
        if df.empty:
            return None

        df['angle_denoised'] = savgol_filter(df['angle'], window_length=11, polyorder=3)

        peaks_all, _ = find_peaks(df['angle_denoised'], height=np.mean(df['angle_denoised']), distance=5)
        if len(peaks_all) < 5:
            print("Warning: Not enough tapping peaks detected for analysis.")
            return None

        start_trim_idx, end_trim_idx = peaks_all[0], peaks_all[-1]
        df_trim = df.iloc[start_trim_idx:end_trim_idx + 1].copy()

        times_denoised = df['time'].iloc[peaks_all].values
        amps_denoised = df['angle_denoised'].iloc[peaks_all].values
        features_denoised = self._calculate_feature_set(times_denoised, amps_denoised, 'denoised')

        peaks_trimmed, _ = find_peaks(df_trim['angle_denoised'], height=np.mean(df_trim['angle_denoised']), distance=5)
        times_trimmed = df_trim['time'].iloc[peaks_trimmed].values
        amps_trimmed = df_trim['angle_denoised'].iloc[peaks_trimmed].values
        features_trimmed = self._calculate_feature_set(times_trimmed, amps_trimmed, 'trimmed')

        final_features = {**features_denoised, **features_trimmed}
        final_features['duration'] = float(df['time'].iloc[-1])

        # ----- 세부 지표(webcam_finger.csv용) -----
        spd, acc = self._derivative(df_trim['angle_denoised'].values, df_trim['time'].values)
        spd_abs = np.abs(spd)
        acc_abs = np.abs(acc)

        peaks, troughs = self._tap_peaks_and_troughs(df_trim['angle_denoised'].values, min_distance=5)
        t_arr = df_trim['time'].values
        if len(peaks) >= 2:
            peak_times = t_arr[peaks]
            periods = np.diff(peak_times)
        else:
            peak_times = np.array([])
            periods = np.array([])

        amplitudes_cycle = []
        if len(peaks) >= 2 and len(troughs) == len(peaks) - 1:
            yv = df_trim['angle_denoised'].values
            for i in range(len(troughs)):
                amp = float(yv[peaks[i]] - yv[troughs[i]])
                amplitudes_cycle.append(max(amp, 0.0))
        amplitudes_cycle = np.array(amplitudes_cycle, dtype=float)

        amplitude_entropy = self._hist_entropy(amplitudes_cycle, bins=10)
        period_entropy = self._hist_entropy(periods, bins=10)
        aperiodicity = float(np.std(periods) / np.mean(periods)) if len(periods) else np.nan

        fi = self._freeze_and_interruptions(df_trim['time'].values, spd_abs, peak_times)

        wx = df_trim['wrist_x'].values if 'wrist_x' in df_trim.columns else np.array([])
        wy = df_trim['wrist_y'].values if 'wrist_y' in df_trim.columns else np.array([])
        dx = np.diff(wx) if wx.size >= 2 else np.array([])
        dy = np.diff(wy) if wy.size >= 2 else np.array([])
        dist = np.hypot(dx, dy)

        wrist_stats = {}
        wrist_stats.update(self._series_stats(dist, 'wrist_mvmnt_dist'))
        wrist_stats.update(self._series_stats(dx,   'wrist_mvmnt_x'))
        wrist_stats.update(self._series_stats(dy,   'wrist_mvmnt_y'))

        speed_stats = self._series_stats(spd_abs, 'speed')
        acc_stats   = self._series_stats(acc_abs, 'acceleration')

        tap_stats = {
            'num_taps_trimmed': int(len(peak_times)),
            'frequency_mean_trimmed': float(1/np.mean(periods)) if len(periods) else np.nan,
            'frequency_median_trimmed': float(1/np.median(periods)) if len(periods) else np.nan,
            'frequency_stdev_trimmed': float(np.std(1/periods)) if len(periods) else np.nan,
            'amplitude_mean_trimmed': float(np.mean(amplitudes_cycle)) if len(amplitudes_cycle) else np.nan,
            'amplitude_median_trimmed': float(np.median(amplitudes_cycle)) if len(amplitudes_cycle) else np.nan,
            'amplitude_stdev_trimmed': float(np.std(amplitudes_cycle)) if len(amplitudes_cycle) else np.nan,
            'amplitude_entropy': float(amplitude_entropy),
            'periodEntropy': float(period_entropy),
            'aperiodicity': float(aperiodicity),
        }

        if len(peak_times) and len(amplitudes_cycle) >= 2:
            n = min(len(peak_times), len(amplitudes_cycle))
            slope, intercept, r_value, p, se = linregress(peak_times[:n], amplitudes_cycle[:n])
            tap_stats['amplitude_decrement_slope_trimmed'] = float(slope)
            tap_stats['amplitude_decrement_r2_trimmed'] = float(r_value**2)
        else:
            tap_stats['amplitude_decrement_slope_trimmed'] = np.nan
            tap_stats['amplitude_decrement_r2_trimmed'] = np.nan

        # denoised 전체 요약을 trimmed 근사로 채움(요약 CSV 맞춤)
        final_features['frequency_mean_denoised']   = tap_stats['frequency_mean_trimmed']
        final_features['frequency_median_denoised'] = tap_stats['frequency_median_trimmed']
        final_features['frequency_stdev_denoised']  = tap_stats['frequency_stdev_trimmed']
        final_features['amplitude_mean_denoised']   = tap_stats['amplitude_mean_trimmed']
        final_features['amplitude_median_denoised'] = tap_stats['amplitude_median_trimmed']
        final_features['amplitude_stdev_denoised']  = tap_stats['amplitude_stdev_trimmed']
        final_features['amplitude_decrement_slope_denoised'] = tap_stats['amplitude_decrement_slope_trimmed']
        final_features['amplitude_decrement_r2_denoised']    = tap_stats['amplitude_decrement_r2_trimmed']

        final_features.update(tap_stats)
        final_features.update(speed_stats)
        final_features.update(acc_stats)
        final_features.update(wrist_stats)
        final_features.update({'numFreeze': fi['numFreeze'], 'numInterruptions': fi['numInterruptions']})

        return final_features

    # -------------------------
    # 저장
    # -------------------------
    def save_results(self):
        final_features = self.calculate_final_features()
        if final_features:
            df_features = pd.DataFrame([final_features])

            # 요약 저장(denoised/trimmed 공통 컬럼 위주)
            summary_cols = [
                'duration',
                'num_taps_denoised',
                'frequency_mean_denoised','frequency_median_denoised','frequency_stdev_denoised',
                'amplitude_mean_denoised','amplitude_median_denoised','amplitude_stdev_denoised',
                'amplitude_decrement_slope_denoised','amplitude_decrement_r2_denoised',
                'num_taps_trimmed',
                'frequency_mean_trimmed','frequency_median_trimmed','frequency_stdev_trimmed',
                'amplitude_mean_trimmed','amplitude_median_trimmed','amplitude_stdev_trimmed',
                'amplitude_decrement_slope_trimmed','amplitude_decrement_r2_trimmed',
            ]
            # 경로는 기존 파일과 동일하게 유지(원하면 상대경로로 바꿔도 됨)
            df_features[[c for c in summary_cols if c in df_features.columns]] \
                .to_csv('D:/PD_DATA/Test_webcam/final_summary_features.csv', index=False)

            df_features.to_csv('D:/PD_DATA/Test_webcam/webcam_finger.csv', index=False)

            print("\n=== Final Analysis Results (preview) ===")
            print(df_features.T)
            print("\n✅ Saved: webcam_finger.csv")

def draw_timer(frame, text):
    # 상단 중앙에 큼지막하게 타이머 표시
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.6
    thickness = 3
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = (w - tw) // 2
    y = 60
    # 반투명 박스
    overlay = frame.copy()
    cv2.rectangle(overlay, (x-16, y-40), (x+tw+16, y+16), (0,0,0), -1)
    alpha = 0.35
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
    # 텍스트
    cv2.putText(frame, text, (x, y), font, scale, (255,255,255), thickness, cv2.LINE_AA)

def main():
    PREP_SEC = 5
    RUN_SEC  = 15
    TOTAL_SEC = PREP_SEC + RUN_SEC

    analyzer = HandTappingAnalyzer()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("=== Hand Tapping (준비 5초 + 실행 15초) ===")
    session_start = time.time()
    recording = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        elapsed = time.time() - session_start

        # 단계별 처리
        if elapsed < PREP_SEC:
            # 준비 단계: 추적은 하되 저장하지 않음
            frame = analyzer.process_frame(frame, record=False)
            remaining = int(PREP_SEC - elapsed + 0.999)
            draw_timer(frame, f"준비: {remaining}s")
        elif elapsed < TOTAL_SEC:
            # 실행 단계: 저장
            frame = analyzer.process_frame(frame, record=True)
            remaining = int(TOTAL_SEC - elapsed + 0.999)
            # 전체 남은 시간(20→0) 표시를 원하면 remaining 로,
            # 실행만 남은 시간(15→0)으로 보려면 int(RUN_SEC - (elapsed-PREP_SEC) + 0.999) 로 교체
            draw_timer(frame, f"실행: {int(RUN_SEC - (elapsed-PREP_SEC) + 0.999)}s")
            recording = True
        else:
            # 자동 종료
            break

        cv2.imshow('Hand Tapping (Auto 20s Timer)', frame)
        # 원하면 중간 종료 허용
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if recording:
        print("\nAnalyzing collected data...")
        analyzer.save_results()
    else:
        print("No recording data was captured.")

if __name__ == "__main__":
    main()
