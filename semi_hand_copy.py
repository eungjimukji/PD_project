# -*- coding: utf-8 -*-
# Adaptive Finger Tapping — 고감도/소신호 대응 + 다중 검증 + UI
# - AdaptiveTappingDetector: 각도·속도·가속도 3중 감지(2/3 만족 + 불응기)
# - Butterworth 저역통과 + Savitzky–Golay + 다단 스무딩
# - 민감도 high/medium/low, 불응기 기본 80ms, 임계 시작 2.5°, 최대 90초
# - HUD: 각도/임계/범위/사유, 색상코딩(탭=녹색/정상=흰색/손없음=빨강), 'r' 리셋
# - 저장: D:\PD_DATA\Test_webcam\severity_like_features.csv

import os, time, math, argparse
import numpy as np
import pandas as pd
import cv2 as cv
import mediapipe as mp

from collections import deque
from numpy.fft import fft
from scipy.signal import savgol_filter, butter, filtfilt, find_peaks
from statistics import median
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# -----------------------
# Common helpers
# -----------------------
def distance(x0,y0,x1,y1):
    return math.sqrt((x0-x1)**2+(y0-y1)**2)

def angular_amplitude_entropy(values, min_val=0, max_val=90, n_buckets=18):
    dA = (max_val - min_val) / (n_buckets - 1)
    buckets = np.arange(min_val, max_val + 1, dA)
    n = np.histogram(values, buckets)[0]
    p = n / n.sum() if n.sum() > 0 else np.zeros_like(n, dtype=float)
    p[p == 0] = 1
    lp = np.log(p)
    return -np.multiply(p, lp).sum() / np.log(n_buckets)

def period_entropy(values, min_val=0, max_val=2, n_buckets=50):
    dA = (max_val - min_val) / (n_buckets - 1)
    buckets = np.arange(min_val, max_val + 1, dA)
    n = np.histogram(values, buckets)[0]
    p = n / n.sum() if n.sum() > 0 else np.zeros_like(n, dtype=float)
    p[p == 0] = 1
    lp = np.log(p)
    return -np.multiply(p, lp).sum() / np.log(n_buckets)

def entropy(p):
    return -(p*np.log(p)).sum()

def iqr(series):
    arr = np.asarray(series, float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0: return np.nan
    q1, q3 = np.percentile(arr, [25,75])
    return float(q3 - q1)

def get_stats(series):
    stats = {}
    arr = np.asarray(series, float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {'median':np.nan,'quartile_range':np.nan,'mean':np.nan,'min':np.nan,'max':np.nan,'stdev':np.nan}
    stats['median'] = median(arr)
    stats['quartile_range'] = iqr(arr)
    stats['mean'] = float(np.mean(arr))
    stats['min'] = float(np.min(arr))
    stats['max'] = float(np.max(arr))
    stats['stdev'] = float(np.std(arr))
    return stats

def denoise(D, WINDOW_SIZE=3, THRESHOLD=3):
    D = list(D)
    Y = []
    for i in range(len(D)):
        Y.append(D[i] if D[i] != -1.0 else np.nan)
    Y = pd.Series(Y).interpolate(method="polynomial", order=3)
    for i in range(len(Y)):
        if Y[i] < 0: Y[i] = -1.0
    for i in range(len(D)):
        if D[i] == -1.0:
            if i>=WINDOW_SIZE: vals_before = D[(i-WINDOW_SIZE):(i-1)]
            else:
                vals_before = D[0:(i-1)]
                for _ in range(WINDOW_SIZE-len(vals_before)): vals_before = [-1.0]+vals_before
            if i<(len(D)-WINDOW_SIZE): vals_after = D[(i+1):(i+WINDOW_SIZE)]
            else:
                vals_after = D[(i+1):]
                for _ in range(WINDOW_SIZE-len(vals_after)): vals_after = vals_after+[-1.0]
            vals = vals_before + [-1.0] + vals_after
            if(len(np.argwhere(np.asarray(vals)==-1.0))<=THRESHOLD):
                D[i] = Y[i]
                if np.isnan(D[i]): D[i] = -1.0
    return np.asarray(D)

def custom_peaks(D, distance_frames):
    D = np.asarray(D, dtype=float)
    distance_frames = max(int(distance_frames), 1)
    peaks, _ = find_peaks(D, distance=distance_frames)
    n_peaks = len(peaks)
    if n_peaks == 0: return peaks
    s = int(np.floor((n_peaks - 1) / 4))
    e = int(np.floor(3 * (n_peaks - 1) / 4))
    if e <= s: return peaks
    mid_vals = D[peaks[s:e]]
    if mid_vals.size == 0: return peaks
    high_peak = np.percentile(mid_vals, 80)
    height = max(1e-6, np.floor(high_peak / 2))
    peaks, _ = find_peaks(D, distance=distance_frames, height=height)
    return peaks

def custom_bottoms(D, distance_frames):
    D = np.asarray(list(D))
    DI = 180 - D
    return custom_peaks(DI, distance_frames)

def linear_regression_fit(series_x, series_y):
    fit = {}
    X = np.asarray(series_x).reshape((-1, 1))
    y = np.asarray(series_y)
    if len(X) < 2:
        fit["fitness_r2"] = np.nan
        fit["slope"] = np.nan
        return fit
    model = LinearRegression().fit(X, y)
    fit["fitness_r2"] = float(model.score(X, y))
    fit["slope"] = float(model.coef_[0])
    return fit

def degree_for_good_fit(series_x, series_y, fitness_threshold=0.90):
    d, r2 = 0, 0
    x = np.asarray(series_x); y = np.asarray(series_y)
    if len(x) < 3: return np.nan
    while r2 < fitness_threshold:
        d += 1
        z = np.polyfit(x, y, min(d, len(x)-1))
        p = np.poly1d(z)
        r2 = r2_score(y, p(x))
        if d >= 10: return d
    return d

# -----------------------
# MediaPipe: 큰 손(auto) 선택
# -----------------------
class HandTrackerCustomized:
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, modelComplexity=1, trackCon=0.5):
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(mode, maxHands, modelComplexity, detectionCon, trackCon)
        self.mpDraw = mp.solutions.drawing_utils

    def handsFinder(self, image, hand='auto', draw=True):
        hand = str(hand).lower()
        imageRGB = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        self.results = self.hands.process(imageRGB)
        landmarks = {}
        if not self.results.multi_hand_landmarks:
            return image, landmarks

        LH_INDEX = -1
        t_label = {"left": "Left", "right": "Right"}
        # auto: WRIST–THUMB_TIP 거리 최대 손
        if hand == "auto" or not self.results.multi_handedness:
            best_idx, best_d = 0, -1.0
            for j, lms in enumerate(self.results.multi_hand_landmarks):
                w = lms.landmark[0]; t = lms.landmark[4]
                d = ((w.x - t.x)**2 + (w.y - t.y)**2) ** 0.5
                if d > best_d: best_d, best_idx = d, j
            LH_INDEX = best_idx
        else:
            cand = [j for j, hd in enumerate(self.results.multi_handedness)
                    if hd.classification[0].label == t_label[hand] and hd.classification[0].score>0.9]
            if len(cand) == 1:
                LH_INDEX = cand[0]
            elif len(cand) >= 2:
                best_idx, best_d = cand[0], -1.0
                for k in cand:
                    lms = self.results.multi_hand_landmarks[k]
                    w = lms.landmark[0]; t = lms.landmark[4]
                    d = ((w.x - t.x)**2 + (w.y - t.y)**2) ** 0.5
                    if d > best_d: best_d, best_idx = d, k
                LH_INDEX = best_idx
            else:
                best_idx, best_d = 0, -1.0
                for j, lms in enumerate(self.results.multi_hand_landmarks):
                    w = lms.landmark[0]; t = lms.landmark[4]
                    d = ((w.x - t.x)**2 + (w.y - t.y)**2) ** 0.5
                    if d > best_d: best_d, best_idx = d, j
                LH_INDEX = best_idx

        if LH_INDEX == -1: return image, landmarks
        handLms = self.results.multi_hand_landmarks[LH_INDEX]
        if draw: self.mpDraw.draw_landmarks(image, handLms, self.mpHands.HAND_CONNECTIONS)

        def LM(i): 
            p = handLms.landmark[i]; return [p.x, p.y, p.z]
        landmarks["WRIST"] = LM(0)
        landmarks["THUMB_TIP"] = LM(4)
        landmarks["INDEX_FINGER_TIP"] = LM(8)
        landmarks["THUMB_CMC"] = LM(1)
        try:
            landmarks["HANDEDNESS"] = self.results.multi_handedness[LH_INDEX].classification[0].label
        except Exception:
            landmarks["HANDEDNESS"] = "Unknown"
        return image, landmarks

# -----------------------
# Signal (논문 지표 계산)
# -----------------------
class Signal:
    NOT_FOUND = -1
    INTERRUPTION_SPEED_THRESHOLD = 50
    INTERRUPTION_MIN_DURATION = 0.20
    FREEZE_SPEED_THRESHOLD = 50
    FREEZE_MIN_DURATION = 0.30

    def __init__(self, raw, wrist_raw, num_frames, duration):
        self.raw_signal = raw
        self.wrist_raw = wrist_raw
        self.raw_fft = fft(self.raw_signal)
        self.NUM_FRAMES = num_frames
        self.DURATION = duration
        self.PER_FRAME_DURATION = self.DURATION/self.NUM_FRAMES if self.NUM_FRAMES>0 else 1/30
        self.denoised_signal, self.wrist_denoised = self.interpolation_and_denoise()

        self.peaks_denoised = self.peak_detection(self.denoised_signal)
        self.peaks_trimmed = (np.asarray(self.peaks_denoised[1:-1]) - self.peaks_denoised[1]) if len(self.peaks_denoised)>2 else np.array([], int)
        self.trimmed_signal = np.asarray(self.denoised_signal[self.peaks_denoised[1]:(self.peaks_denoised[-2]+1)]) if len(self.peaks_denoised)>2 else np.asarray(self.denoised_signal)
        self.wrist_trimmed = self.wrist_denoised[self.peaks_denoised[1]:(self.peaks_denoised[-2]+1)] if len(self.peaks_denoised)>2 else self.wrist_denoised

        self.signals = {'r':self.raw_signal, 'd':self.denoised_signal, 't':self.trimmed_signal}
        self.peaks = {'d':self.peaks_denoised, 't':self.peaks_trimmed}
        self.periods_denoised, self.periods_trimmed = [], []
        self.speed_denoised, self.speed_trimmed = [], []
        self.acceleration_denoised, self.acceleration_trimmed = [], []

        for i in range(1,len(self.peaks_denoised)):
            self.periods_denoised.append((self.peaks_denoised[i]-self.peaks_denoised[i-1])*self.PER_FRAME_DURATION)
        for i in range(1,len(self.peaks_trimmed)):
            self.periods_trimmed.append((self.peaks_trimmed[i]-self.peaks_trimmed[i-1])*self.PER_FRAME_DURATION)

        for i in range(0,len(self.denoised_signal)-1):
            self.speed_denoised.append(self.denoised_signal[i+1]-self.denoised_signal[i])
        self.speed_denoised = np.asarray(self.speed_denoised)/self.PER_FRAME_DURATION

        for i in range(0,len(self.trimmed_signal)-1):
            self.speed_trimmed.append(self.trimmed_signal[i+1]-self.trimmed_signal[i])
        self.speed_trimmed = np.asarray(self.speed_trimmed)/self.PER_FRAME_DURATION
        self.speeds = {'d':self.speed_denoised, 't':self.speed_trimmed}

        for i in range(0,len(self.speed_denoised)-1):
            self.acceleration_denoised.append(self.speed_denoised[i+1]-self.speed_denoised[i])
        self.acceleration_denoised = np.asarray(self.acceleration_denoised)/self.PER_FRAME_DURATION

        for i in range(0,len(self.speed_trimmed)-1):
            self.acceleration_trimmed.append(self.speed_trimmed[i+1]-self.speed_trimmed[i])
        self.acceleration_trimmed = np.asarray(self.acceleration_trimmed)/self.PER_FRAME_DURATION

    def interpolation_and_denoise(self):
        D = denoise(self.raw_signal)
        first_frame = self.NOT_FOUND; last_frame = self.NOT_FOUND
        max_first = -1; max_last = -1; max_len = 0
        for i in range(len(D)):
            if D[i]!=self.NOT_FOUND:
                if first_frame==self.NOT_FOUND: first_frame = i
                else:
                    last_frame = i
                    num = last_frame-first_frame+1
                    if num>max_len: max_len, max_first, max_last = num, first_frame, last_frame
            else:
                first_frame = self.NOT_FOUND; last_frame = self.NOT_FOUND
        if max_first==-1:
            return D, [(self.NOT_FOUND,self.NOT_FOUND)]*len(D)
        D = D[max_first:max_last+1]; W = self.wrist_raw[max_first:max_last+1]
        return D, W

    def peak_detection(self, D):
        MIN_PERIOD = 0.15
        d_min = int(MIN_PERIOD/self.PER_FRAME_DURATION)
        peaks = custom_peaks(D, distance_frames=max(d_min,1))
        bottoms = custom_bottoms(D, max(d_min,1))
        BOTTOM_MAX_HEIGHT = 10
        out = [peaks[0]] if len(peaks)>0 else []
        for i in range(0,len(peaks)-1):
            min_val = float(np.min(D[peaks[i]:peaks[i+1]])) if peaks[i+1]>peaks[i] else 180.0
            if min_val<BOTTOM_MAX_HEIGHT: out.append(peaks[i+1])
        return out

    def aperiodicity(self, ver):
        X = fft(self.signals[ver.lower()])
        P = np.square(np.abs(X)); s = P.sum()
        if s==0: return np.nan
        return entropy(P/s)

    def interruption_count(self, ver):
        n = 0; S = np.abs(self.speeds[ver.lower()]); t = 0
        for i in range(len(S)):
            if S[i]<=50: t += 1
            else:
                if (t*self.PER_FRAME_DURATION)>=0.20: n += 1
                t = 0
        return n

    def freeze_count(self, ver):
        n = 0; S = np.abs(self.speeds[ver.lower()]); t = 0
        for i in range(len(S)):
            if S[i]<=50: t += 1
            else:
                if (t*self.PER_FRAME_DURATION)>=0.30: n += 1
                t = 0
        return n

    def max_freeze_duration(self, ver):
        S = np.abs(self.speeds[ver.lower()])
        t = 0; t_max = 0
        for i in range(len(S)):
            if S[i]<=50: t += 1
            else:
                if t>t_max: t_max = t
                t = 0
        return (t_max*self.PER_FRAME_DURATION)

    def amplitude_decrement(self, ver):
        D = self.signals[ver]; t = self.peaks[ver]
        A = D[t] if len(t)>0 else np.array([])
        n = len(A)
        if n<2:
            return {"fitness_r2":np.nan,"slope":np.nan,"end_to_mean":np.nan,"fit_min_degree":np.nan,"last_to_first_half":np.nan}
        n1 = round(n/2)
        feats = linear_regression_fit(t, -A)
        feats['end_to_mean'] = float(np.mean(A) - A[-1])
        feats['fit_min_degree'] = degree_for_good_fit(t, A)
        feats['last_to_first_half'] = float(np.mean(A[:(n1+1)]) - np.mean(A[(n1+1):]))
        return feats

    def amplitude_stats(self, ver):
        D = self.signals[ver]; t = self.peaks[ver]
        A = D[t] if len(t)>0 else np.array([])
        name = {"d":"denoised","t":"trimmed"}[ver]
        feats = get_stats(A)
        out = {f"amplitude_{k}_{name}":v for k,v in feats.items()}
        out[f"amplitude_entropy_{name}"] = angular_amplitude_entropy(A) if len(A)>0 else np.nan
        return out

    def wrist_movements(self):
        W = self.wrist_trimmed; n = len(W)
        mx,my,md = [],[],[]
        for i in range(1,n):
            (x1,y1) = W[i]; (x0,y0) = W[i-1]
            if x1==self.NOT_FOUND or x0==self.NOT_FOUND:
                mx.append(0); my.append(0); md.append(0)
            else:
                mx.append((x1-x0)/self.PER_FRAME_DURATION)
                my.append((y1-y0)/self.PER_FRAME_DURATION)
                md.append((distance(x0,y0,x1,y1))/self.PER_FRAME_DURATION)
        out = {}
        for k,v in get_stats(np.abs(mx)).items(): out['wrist_mvmnt_x_'+k] = v
        for k,v in get_stats(np.abs(my)).items(): out['wrist_mvmnt_y_'+k] = v
        for k,v in get_stats(np.abs(md)).items(): out['wrist_mvmnt_dist_'+k] = v
        return out

# -----------------------
# Adaptive Tapping Detector (핵심)
# -----------------------
class AdaptiveTappingDetector:
    """
    - 적응 임계(thr_angle): 최근 신호 범위를 EMA로 학습 (최소 2.5°)
    - 다중 검출: A(각도범위), B(속도부호전환), C(가속도스파이크)
      · 3조건 중 2개 이상 + 불응기 → 탭 인정
    """
    def __init__(self, sensitivity="high", min_peak_interval_ms=80, thr_start_deg=2.5):
        self.sensitivity = sensitivity
        self.min_peak_interval_ms = int(min_peak_interval_ms)
        self.thr_angle = float(thr_start_deg)
        self.last_tap_t = 0.0

        # 민감도 프리셋
        if sensitivity == "high":
            self.alpha_thr = 0.12   # 적응 속도
            self.vel_zero = 30.0    # 속도 near-zero 기준(°/s)
            self.acc_quantile = 0.80
            self.prom_min = 3.0
        elif sensitivity == "low":
            self.alpha_thr = 0.06
            self.vel_zero = 45.0
            self.acc_quantile = 0.90
            self.prom_min = 6.0
            self.min_peak_interval_ms = max(self.min_peak_interval_ms, 100)
            self.thr_angle = max(self.thr_angle, 4.0)
        else:  # medium
            self.alpha_thr = 0.09
            self.vel_zero = 35.0
            self.acc_quantile = 0.85
            self.prom_min = 4.5

        # buffers
        self.angles = deque(maxlen=64)
        self.smooth = deque(maxlen=64)
        self.ts = deque(maxlen=64)
        self.vel = deque(maxlen=64)
        self.vel_ts = deque(maxlen=64)
        self.acc = deque(maxlen=64)

        # UI
        self._last_color = (255,255,255)
        self._last_reason = "init"

    # 안전 Savitzky–Golay
    def _safe_savgol(self, arr, max_win=9, poly=2):
        n = len(arr)
        if n < 5: return np.array(arr, float)
        WL = min(max_win, n if n % 2 == 1 else n-1)
        WL = max(5, WL)
        try:
            return savgol_filter(arr, WL, poly, mode="interp")
        except Exception:
            return np.array(arr, float)

    # 버터워스 저역통과 (샘플 적을 땐 생략)
    def _butter_lowpass(self, arr, fs, cutoff_hz=8.0, order=2):
        if fs <= 0: return np.array(arr, float)
        cutoff = min(cutoff_hz, 0.45*fs)
        try:
            b,a = butter(order, cutoff, btype='low', fs=fs)
            if len(arr) >= 12:
                return filtfilt(b, a, arr, method="pad")
            else:
                return np.array(arr, float)
        except Exception:
            return np.array(arr, float)

    def update(self, angle, now):
        self.angles.append(float(angle))
        self.ts.append(float(now))
        # FPS 추정
        fs = 30.0
        if len(self.ts) >= 5 and (self.ts[-1] - self.ts[0]) > 0:
            fs = (len(self.ts)-1)/(self.ts[-1]-self.ts[0])

        # 다단 스무딩
        arr = np.array(self.angles, float)
        sm1 = self._butter_lowpass(arr, fs, cutoff_hz=8.0, order=2)
        sm2 = self._safe_savgol(sm1, max_win=9, poly=2)
        self.smooth.append(float(sm2[-1]))

        # 속도(최근 두 점), 가속도(최근 두 속도)
        if len(self.smooth) >= 2 and (self.ts[-1]-self.ts[-2]) > 0:
            v = (self.smooth[-1]-self.smooth[-2]) / (self.ts[-1]-self.ts[-2])
            self.vel.append(float(v))
            self.vel_ts.append(self.ts[-1])
        if len(self.vel) >= 2 and (self.vel_ts[-1]-self.vel_ts[-2]) > 0:
            a = (self.vel[-1]-self.vel[-2]) / (self.vel_ts[-1]-self.vel_ts[-2])
            self.acc.append(float(a))

        # 적응 임계(최근 12~32 프레임 범위 기반)
        if len(self.smooth) >= 12:
            L = min(32, len(self.smooth))
            local = np.array(list(self.smooth)[-L:], float)
            rng = float(np.max(local) - np.min(local))
            target = max(2.5, 0.5*rng)  # 범위 절반, 최소 2.5°
            self.thr_angle = (1-self.alpha_thr)*self.thr_angle + self.alpha_thr*target

    def decide(self, now):
        if len(self.smooth) < 5:
            self._last_color = (255,255,255); self._last_reason = "warming"
            return False, "warming"

        refractory_ok = (now - self.last_tap_t)*1000.0 >= self.min_peak_interval_ms

        L = min(15, len(self.smooth))
        local = np.array(list(self.smooth)[-L:], float)
        local_v = np.array(list(self.vel)[-L:], float) if len(self.vel)>0 else np.array([])
        local_a = np.array(list(self.acc)[-L:], float) if len(self.acc)>0 else np.array([])

        reason = []
        # A) 각도 진폭
        amp = float(np.max(local) - np.min(local))
        A = amp >= max(self.thr_angle, self.prom_min)
        if A: reason.append(f"A:amp {amp:.1f}≥{max(self.thr_angle,self.prom_min):.1f}")

        # B) 속도 부호전환(+→0/−) 근방
        B = False
        if len(local_v) >= 3:
            sign_change = (local_v[-2] > 0 and local_v[-1] <= 0)
            near_zero = abs(local_v[-2]) <= self.vel_zero
            B = sign_change and near_zero
            if B: reason.append("B:vel sign↓ & near0")

        # C) 가속도 스파이크(상위 백분위)
        C = False
        if len(local_a) >= 5:
            thr_a = np.percentile(np.abs(local_a), int(self.acc_quantile*100))
            C = (abs(local_a[-1]) >= thr_a) and (thr_a > 0)
            if C: reason.append(f"C:acc spike |a|={abs(local_a[-1]):.0f}≥{thr_a:.0f}")

        ok = refractory_ok and ((A and B) or (A and C) or (B and C))
        if ok:
            self.last_tap_t = now
            self._last_color = (0,255,0); self._last_reason = "; ".join(reason) if reason else "tap"
            return True, self._last_reason
        else:
            self._last_color = (255,255,255); self._last_reason = " | ".join(reason) if reason else "idle"
            return False, self._last_reason

# -----------------------
# 최종 피처 계산 (논문 로직)
# -----------------------
def get_final_features(data):
    signal = Signal(data['D_raw'], data['W_raw'], data['num_frames'], data['duration'])
    features = signal.wrist_movements()

    # Rhythm
    features['aperiodicity_denoised'] = signal.aperiodicity('d')
    features['aperiodicity_trimmed'] = signal.aperiodicity('t')
    features['periodEntropy_denoised'] = period_entropy(signal.periods_denoised)
    features['periodEntropy_trimmed'] = period_entropy(signal.periods_trimmed)
    features['periodVarianceNorm_denoised'] = np.var(signal.periods_denoised)/np.max(signal.periods_denoised) if len(signal.periods_denoised) else np.nan
    features['periodVarianceNorm_trimmed'] = np.var(signal.periods_trimmed)/np.max(signal.periods_trimmed) if len(signal.periods_trimmed) else np.nan
    features['numInterruptions_denoised'] = signal.interruption_count('d')
    features['numInterruptions_trimmed'] = signal.interruption_count('t')
    features['numFreeze_denoised'] = signal.freeze_count('d')
    features['numFreeze_trimmed'] = signal.freeze_count('t')
    features['maxFreezeDuration_denoised'] = signal.max_freeze_duration('d')
    features['maxFreezeDuration_trimmed'] = signal.max_freeze_duration('t')

    # Period/Freq
    psd = get_stats(signal.periods_denoised); pst = get_stats(signal.periods_trimmed)
    for k in psd.keys(): features['period_'+k+"_denoised"] = psd[k]
    for k in pst.keys(): features['period_'+k+"_trimmed"] = pst[k]
    features['period_entropy_denoised'] = period_entropy(signal.periods_denoised)
    features['period_entropy_trimmed'] = period_entropy(signal.periods_trimmed)

    inv_d = (1.0/np.asarray(signal.periods_denoised)) if len(signal.periods_denoised) else np.array([])
    inv_t = (1.0/np.asarray(signal.periods_trimmed)) if len(signal.periods_trimmed) else np.array([])
    fsd = get_stats(inv_d); fst = get_stats(inv_t)
    for k in fsd.keys(): features['frequency_'+k+"_denoised"] = fsd[k]
    for k in fst.keys(): features['frequency_'+k+"_trimmed"] = fst[k]
    freq_fit_d = linear_regression_fit(np.arange(0,len(inv_d)), inv_d)
    for k in freq_fit_d.keys(): features['frequency_lr_'+k+'_denoised'] = freq_fit_d[k]
    freq_fit_t = linear_regression_fit(np.arange(0,len(inv_t)), inv_t)
    for k in freq_fit_t.keys(): features['frequency_lr_'+k+'_trimmed'] = freq_fit_t[k]
    features['frequency_fit_min_degree_denoised'] = degree_for_good_fit(np.arange(0,len(inv_d)), inv_d)
    features['frequency_fit_min_degree_trimmed'] = degree_for_good_fit(np.arange(0,len(inv_t)), inv_t)

    # Amplitude / decrement
    for k,v in Signal.amplitude_stats(signal, 'd').items(): features[k] = v
    for k,v in Signal.amplitude_stats(signal, 't').items(): features[k] = v
    if len(signal.peaks['d'])>=2:
        amp_dec_d = signal.amplitude_decrement('d')
        for k in amp_dec_d.keys(): features['amplitude_decrement_'+k+'_denoised'] = amp_dec_d[k]
    else:
        for k in ['slope','fitness_r2','end_to_mean','fit_min_degree','last_to_first_half']:
            features['amplitude_decrement_'+k+'_denoised'] = np.nan
    if len(signal.peaks['t'])>=2:
        amp_dec_t = signal.amplitude_decrement('t')
        for k in amp_dec_t.keys(): features['amplitude_decrement_'+k+'_trimmed'] = amp_dec_t[k]
    else:
        for k in ['slope','fitness_r2','end_to_mean','fit_min_degree','last_to_first_half']:
            features['amplitude_decrement_'+k+'_trimmed'] = np.nan

    # Counts / Speed / Acc
    features['num_peaks_trimmed']  = int(len(signal.peaks['t']))
    features['num_peaks_denoised'] = int(len(signal.peaks['d']))
    npd = max(features['num_peaks_denoised'], 1)
    npt = max(features['num_peaks_trimmed'], 1)
    features['num_interruptions_norm_denoised'] = features['numInterruptions_denoised']/npd
    features['num_freeze_norm_denoised'] = features['numFreeze_denoised']/npd
    features['num_interruptions_norm_trimmed'] = features['numInterruptions_trimmed']/npt
    features['num_freeze_norm_trimmed'] = features['numFreeze_trimmed']/npt

    ssd = get_stats(np.abs(signal.speed_denoised))
    for k in ssd.keys(): features['speed_'+k+"_denoised"] = ssd[k]
    sst = get_stats(np.abs(signal.speed_trimmed))
    for k in sst.keys(): features['speed_'+k+"_trimmed"] = sst[k]
    asd = get_stats(np.abs(signal.acceleration_denoised))
    for k in asd.keys(): features['acceleration_'+k+"_denoised"] = asd[k]
    ast = get_stats(np.abs(signal.acceleration_trimmed))
    for k in ast.keys(): features['acceleration_'+k+"_trimmed"] = ast[k]
    return features

# -----------------------
# UI & Capture (10 taps)
# -----------------------
def draw_banner(frame, text, color=(255,255,255)):
    h, w = frame.shape[:2]
    font = cv.FONT_HERSHEY_SIMPLEX
    scale = 1.2; thick = 2
    (tw, _), _ = cv.getTextSize(text, font, scale, thick)
    x = (w - tw)//2; y = 40
    overlay = frame.copy()
    cv.rectangle(overlay, (x-12, y-30), (x+tw+12, y+12), (0,0,0), -1)
    cv.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
    cv.putText(frame, text, (x, y), font, scale, color, thick, cv.LINE_AA)

def collect_10taps_from_webcam(camera=0, hand='auto', warmup=2, target_taps=10, show=True,
                               max_seconds=90, unmirror_input=True,
                               sensitivity="high", min_peak_interval_ms=80, thr_start_deg=2.5,
                               show_debug=True):
    cap = cv.VideoCapture(camera, cv.CAP_DSHOW)
    if not cap.isOpened(): raise RuntimeError("Error: Could not open webcam.")
    tracker = HandTrackerCustomized()
    detector = AdaptiveTappingDetector(sensitivity, min_peak_interval_ms, thr_start_deg)

    start = time.time()
    D_raw, W_raw = [], []
    peak_count = 0
    angle_hist = deque(maxlen=64); ts_hist = deque(maxlen=64)

    while True:
        ok, frame = cap.read()
        if not ok: break
        now = time.time(); elapsed = now - start
        h, w = frame.shape[:2]
        if unmirror_input: frame = cv.flip(frame, 1)

        # 종료 조건
        if elapsed > max_seconds:
            draw_banner(frame, "자동 종료(시간 한도)", color=(255,255,0))
            if show: cv.imshow("Finger Tapping (10 taps)", frame); cv.waitKey(800)
            break

        visual, landmarks = tracker.handsFinder(frame, hand=hand, draw=True)

        # 키 입력
        key = cv.waitKey(1) & 0xFF if show else 255
        if key == ord('q'): break
        if key == ord('r'):
            peak_count = 0
            detector.last_tap_t = 0.0
            detector.thr_angle = float(thr_start_deg)
            angle_hist.clear(); ts_hist.clear()

        if elapsed < warmup:
            draw_banner(visual, f"준비: {int(warmup - elapsed + 0.999)}s")
            if show: cv.imshow("Finger Tapping (10 taps)", visual)
            continue

        if "WRIST" in landmarks:
            wrist_x = int(landmarks["WRIST"][0]*w); wrist_y = int(landmarks["WRIST"][1]*h)
            thumb_x = int(landmarks["THUMB_TIP"][0]*w); thumb_y = int(landmarks["THUMB_TIP"][1]*h)
            index_x = int(landmarks["INDEX_FINGER_TIP"][0]*w); index_y = int(landmarks["INDEX_FINGER_TIP"][1]*h)

            # 가이드 라인
            cv.line(visual, (wrist_x, wrist_y), (thumb_x, thumb_y), (255,0,0), 2)
            cv.line(visual, (wrist_x, wrist_y), (index_x, index_y), (0,0,255), 2)

            # 각도
            Vector_WT = ((thumb_x-wrist_x),(thumb_y-wrist_y))
            Vector_WI = ((index_x-wrist_x),(index_y-wrist_y))
            dot = Vector_WT[0]*Vector_WI[0] + Vector_WT[1]*Vector_WI[1]
            denom = (math.sqrt(Vector_WT[0]**2+Vector_WT[1]**2)*math.sqrt(Vector_WI[0]**2+Vector_WI[1]**2))
            cosx = (dot/denom) if denom>0 else 1.0
            cosx = np.minimum(cosx, 1.0)
            angle = (math.acos(cosx)*180)/math.pi

            D_raw.append(angle)

            # wrist 정규화 좌표(진폭/속도 스케일링 영향 줄임)
            thumb_cmc_x = int(landmarks["THUMB_CMC"][0]*w); thumb_cmc_y = int(landmarks["THUMB_CMC"][1]*h)
            w_norm = distance(wrist_x, wrist_y, thumb_cmc_x, thumb_cmc_y);  w_norm = w_norm if w_norm>0 else 1.0
            W_raw.append((wrist_x/w_norm, wrist_y/w_norm))

            # Detector 업데이트/판정
            detector.update(angle, now)
            tap, why = detector.decide(now)
            if tap: peak_count += 1

            # HUD
            angle_hist.append(angle); ts_hist.append(now)
            rng = float(np.max(angle_hist)-np.min(angle_hist)) if len(angle_hist)>=3 else 0.0
            hud1 = f"ang={angle:5.1f}°  thr~{detector.thr_angle:4.1f}°  range~{rng:4.1f}°  sens={sensitivity}  N={peak_count}"
            hud2 = f"{why}" if show_debug else ""
            draw_banner(visual, f"탭 {peak_count}/{target_taps}", color=detector._last_color)
            cv.putText(visual, hud1, (10, h-36), cv.FONT_HERSHEY_PLAIN, 1.4, (220,220,220), 2)
            if show_debug: cv.putText(visual, hud2, (10, h-14), cv.FONT_HERSHEY_PLAIN, 1.2, (180,255,180), 2)
        else:
            D_raw.append(-1.0); W_raw.append((-1.0,-1.0))
            draw_banner(visual, "손이 보이지 않습니다", color=(0,0,255))

        if show: cv.imshow("Finger Tapping (10 taps)", visual)

        if peak_count >= target_taps:
            tail = time.time()
            while time.time()-tail < 0.3:
                ok2, f2 = cap.read()
                if not ok2: break
                if unmirror_input: f2 = cv.flip(f2, 1)
            break

    cap.release(); cv.destroyAllWindows()

    duration = max(0.0, time.time() - start - warmup)
    return {"D_raw": np.asarray(D_raw, float), "W_raw": W_raw, "num_frames": len(D_raw), "duration": float(duration)}

# -----------------------
# 저장
# -----------------------
def save_with_schema(features: dict, out_csv: str, schema_ref: str = None):
    df = pd.DataFrame([features])
    if schema_ref and os.path.exists(schema_ref):
        try:
            ref_cols = list(pd.read_csv(schema_ref, nrows=1).columns)
            for c in ref_cols:
                if c not in df.columns: df[c] = np.nan
            df = df[ref_cols]
        except Exception as e:
            print(f"⚠️ schema_ref 무시: {e}")
    out_csv = os.path.abspath(out_csv)
    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    base, ext = os.path.splitext(out_csv);  ext = ext if ext else '.csv'
    for _ in range(3):
        try:
            df.to_csv(out_csv, index=False, encoding='utf-8-sig')
            print(f"✅ Saved: {out_csv} (rows=1, cols={df.shape[1]})"); return out_csv
        except PermissionError as e:
            print(f"⚠️ PermissionError: {e} → 파일 닫고 재시도"); time.sleep(0.5)
            out_csv = f"{base}_{int(time.time())}{ext}"
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), os.path.basename(out_csv))
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    print(f"⚠️ 임시 저장: {tmp}"); return tmp

# -----------------------
# main
# -----------------------
def str2bool(s): return str(s).strip().lower() in ('1','true','yes','y','t')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", type=str, default="auto", choices=["left", "right", "auto"])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--target_taps", type=int, default=10)
    ap.add_argument("--schema_ref", type=str, default="")
    ap.add_argument("--out", type=str, default=r"D:\\PD_DATA\\Test_webcam\\severity_like_features.csv")
    ap.add_argument("--unmirror_input", type=str, default="yes", help="yes: 좌우 반전 해제(미러→정상)")
    # 고감도 감지 파라미터
    ap.add_argument("--sensitivity", type=str, default="high", choices=["high","medium","low"])
    ap.add_argument("--min_peak_interval_ms", type=int, default=80)   # 낮은 불응기
    ap.add_argument("--thr_start_deg", type=float, default=2.5)       # 초기 임계
    ap.add_argument("--max_seconds", type=int, default=90)
    ap.add_argument("--debug", type=int, default=1)
    args = ap.parse_args()

    print(f"[FingerTapping] hand={args.hand} sens={args.sensitivity} target={args.target_taps} thr0={args.thr_start_deg}°")

    data = collect_10taps_from_webcam(camera=args.camera, hand=args.hand,
                                      warmup=args.warmup, target_taps=args.target_taps,
                                      unmirror_input=str2bool(args.unmirror_input),
                                      sensitivity=args.sensitivity,
                                      min_peak_interval_ms=args.min_peak_interval_ms,
                                      thr_start_deg=args.thr_start_deg,
                                      max_seconds=args.max_seconds,
                                      show_debug=bool(args.debug))

    if len(data["D_raw"]) < 30:
        print("⚠️ 유효 프레임이 너무 적습니다. 다시 측정해 주세요."); return

    print("특징 추출 중...")
    feats = get_final_features(data)
    # 메타 기본값
    feats.setdefault("filename","webcam_session")
    feats.setdefault("diagnosed", np.nan)
    feats.setdefault("Rating", np.nan); feats.setdefault("Rating5", np.nan)
    feats.setdefault("gender", np.nan);  feats.setdefault("age", np.nan)
    feats.setdefault("hand", args.hand); feats.setdefault("Unnamed: 0", 0)

    save_with_schema(feats, args.out, args.schema_ref)
    print("완료!")

if __name__ == "__main__":
    main()
