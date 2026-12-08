import os, glob, pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter1d

DATA_DIR = "."
DT = 1.0
MEAN_WN = 250.0

def load_vec(name):
    paths = [p for p in glob.glob(os.path.join(DATA_DIR, name + ".*"))
             if os.path.splitext(p)[0].endswith(name)]
    if not paths:
        raise FileNotFoundError(f"No file named {name}.* in {os.path.abspath(DATA_DIR)}")
    p = paths[0]; ext = os.path.splitext(p)[1].lower()
    if ext == ".npy":
        x = np.load(p, allow_pickle=True)
    elif ext == ".mat":
        from scipy.io import loadmat
        m = loadmat(p); key = [k for k in m if not k.startswith("__")][0]; x = m[key]
    elif ext in (".csv", ".txt"):
        x = np.loadtxt(p, delimiter="," if ext == ".csv" else None)
    elif ext in (".pkl", ".pickle"):
        with open(p, "rb") as f: x = pickle.load(f)
    else:
        raise ValueError(f"Unknown file type {ext}")
    return np.asarray(x, dtype=float).ravel()

def to_binary(spk, n):
    # Binary 0/1 vector stays as is; spike times (ms) are turned into a binary vector of length n
    if len(spk) == n and np.all(np.isin(spk, [0, 1])):
        return spk.astype(int)
    b = np.zeros(n, dtype=int)
    idx = np.round(spk / DT).astype(int)
    np.add.at(b, idx[(idx >= 0) & (idx < n)], 1)
    return b

wn  = load_vec("white_noise")
st  = load_vec("stimulus")
wn_spk = to_binary(load_vec("white_noise_spikes"), len(wn))
st_spk = to_binary(load_vec("stimulus_spikes"), len(st))

print(f"white noise: {len(wn)/1000/60:.1f} min, mean {wn.mean():.1f} cd/m^2, {wn_spk.sum()} spikes "
      f"({wn_spk.sum()/(len(wn)/1000):.1f} Hz)")
print(f"stimulus:    {len(st)/1000:.1f} s,   mean {st.mean():.1f} cd/m^2, {st_spk.sum()} spikes "
      f"({st_spk.sum()/(len(st)/1000):.1f} Hz)")


WIN_MS = 300
W = int(WIN_MS / DT)

s_wn = wn - MEAN_WN                       # zero-mean white noise
spike_idx = np.flatnonzero(wn_spk)
spike_idx = spike_idx[spike_idx >= W - 1] # need a full window before the spike

# segments[i, k] = s(t_i - tau_k), tau_k = 0..W-1 ms
tau = np.arange(W) * DT
segments = s_wn[spike_idx[:, None] - np.arange(W)[None, :]]
STA = segments.mean(axis=0)               # STA(tau), cd/m^2

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(-tau, STA, color="purple")
ax.axhline(0, color="k", lw=0.8); ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("time relative to spike [ms]  (negative = before spike)")
ax.set_ylabel("STA [cd/m$^2$] (mean subtracted)")
ax.set_title(f"Spike-triggered average of the white noise (n = {len(spike_idx)} spikes, window = {WIN_MS} ms)")
plt.tight_layout(); plt.show()

pk = np.argmax(np.abs(STA))
print(f"Largest STA deviation: {STA[pk]:+.2f} cd/m^2, {tau[pk]:.0f} ms before the spike")
print(f"Noise level far from the spike (last 50 ms of window): std = {STA[-50:].std():.2f} cd/m^2")

def linear_filter(s, D, dt=DT):
    # L(t) = sum_tau D(tau) s(t - tau) dt  (causal convolution, first len(D)-1 samples incomplete)
    return np.convolve(s, D)[: len(s)] * dt

L_wn = linear_filter(s_wn, STA)
valid = np.arange(len(L_wn)) >= W - 1

t0 = 60_000
seg = slice(t0, t0 + 2000)
t_s = np.arange(len(L_wn)) * DT / 1000

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t_s[seg], L_wn[seg], color="darkred", lw=1, label="L(t)")
sp = np.flatnonzero(wn_spk[seg]) + t0
ax.plot(t_s[sp], np.full(len(sp), L_wn[seg].max() * 1.1), "|", color="k", ms=10, label="spikes")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("time [s]"); ax.set_ylabel("L(t) [(cd/m$^2$)$^2$·ms]")
ax.set_title("Linear filter output L(t) for the white noise (2 s)")
ax.legend(loc="upper right"); plt.tight_layout(); plt.show()

Lv, spk_v = L_wn[valid], wn_spk[valid]
lo, hi = np.percentile(Lv, [0.5, 99.5])
edges = np.linspace(lo, hi, 16)
centers = (edges[:-1] + edges[1:]) / 2

bin_id = np.digitize(Lv, edges) - 1                # 0..14 inside the range
inside = (bin_id >= 0) & (bin_id < 15)
time_s  = np.bincount(bin_id[inside], minlength=15) * DT / 1000
counts  = np.bincount(bin_id[inside], weights=spk_v[inside], minlength=15)
rate_hz = counts / time_s

for c, ts, n, r in zip(centers, time_s, counts, rate_hz):
    print(f"L = {c:9.0f}   time = {ts:7.1f} s   spikes = {n:6.0f}   rate = {r:6.1f} Hz")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(centers, rate_hz, color="k", zorder=3, label="data: rate per L bin")
ax.axhline(0, color="gray", lw=0.6)
ax.set_xlabel("L(t) [(cd/m$^2$)$^2$·ms]"); ax.set_ylabel("firing rate [Hz]")
ax.set_title("Firing rate as a function of L(t) (white noise)")
ax.legend(); plt.tight_layout(); plt.show()

a, b = np.polyfit(centers, rate_hz, 1)
Lgrid = np.linspace(lo, hi, 400)

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(centers, rate_hz, color="k", zorder=3, label="data: rate per L bin")
ax.plot(Lgrid, a * Lgrid + b, "r--", label=f"linear fit: r = {a:.2e}·L + {b:.1f}")
ax.axhline(0, color="gray", lw=0.6)
ax.set_xlabel("L(t) [(cd/m$^2$)$^2$·ms]"); ax.set_ylabel("firing rate [Hz]")
ax.set_title("Firing rate vs L(t) with a linear fit")
ax.legend(); plt.tight_layout(); plt.show()
print(f"Linear fit gives r < 0 for L < {-b/a:.0f}")

R_MAX, G1 = 100.0, 0.0003

def sigmoid(L, L_half, r_max=R_MAX, g1=G1):
    return r_max / (1 + np.exp(g1 * (L_half - L)))

(L_half,), _ = curve_fit(lambda L, Lh: sigmoid(L, Lh), centers, rate_hz,
                         p0=[centers[np.argmin(np.abs(rate_hz - R_MAX / 2))]])

order = np.argsort(rate_hz)
L_half_interp = np.interp(R_MAX / 2, rate_hz[order], centers[order]) if rate_hz.max() >= R_MAX / 2 else np.nan
print(f"L_1/2 (fit)          = {L_half:.0f} (cd/m^2)^2·ms")
print(f"L_1/2 (50 Hz cross)  = {L_half_interp:.0f} (cd/m^2)^2·ms")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(centers, rate_hz, color="k", zorder=3, label="data: rate per L bin")
ax.plot(Lgrid, a * Lgrid + b, "r--", label="linear fit")
ax.plot(Lgrid, sigmoid(Lgrid, L_half), color="green", lw=2,
        label=f"sigmoid ($r_{{max}}$=100 Hz, $g_1$=0.0003, $L_{{1/2}}$={L_half:.0f})")
ax.axhline(0, color="gray", lw=0.6); ax.axhline(R_MAX, color="gray", lw=0.6, ls=":")
ax.set_xlabel("L(t) [(cd/m$^2$)$^2$·ms]"); ax.set_ylabel("firing rate [Hz]")
ax.set_title("Linear vs sigmoid rate function")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

MEAN_ST = MEAN_WN
print(f"stimulus mean = {st.mean():.1f} cd/m^2 (subtracting {MEAN_ST})")

L_st = linear_filter(st - MEAN_ST, STA)
r_est = sigmoid(L_st, L_half)

SIGMA_MS = 10
r_real = gaussian_filter1d(st_spk.astype(float), SIGMA_MS / DT) * (1000 / DT)

ok = np.arange(len(st)) >= W - 1
corr = np.corrcoef(r_est[ok], r_real[ok])[0, 1]
print(f"Correlation between predicted and real rate (whole 20 s): r = {corr:.2f}")
print(f"Mean rate: predicted {r_est[ok].mean():.1f} Hz, real {r_real[ok].mean():.1f} Hz")

t0 = 5_000
seg = slice(t0, t0 + 2000)
t = np.arange(len(st)) * DT / 1000

fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                               gridspec_kw={"height_ratios": [1, 2]})
ax0.plot(t[seg], st[seg], color="tab:blue", lw=1)
ax0.set_ylabel("stimulus [cd/m$^2$]")
ax0.set_title("Held-out stimulus and the model prediction")
ax1.plot(t[seg], r_real[seg], color="k", lw=1.2, label=f"real rate (spikes, Gaussian σ={SIGMA_MS} ms)")
ax1.plot(t[seg], r_est[seg], color="green", lw=1.2, label="predicted rate F(L(t))")
sp = np.flatnonzero(st_spk[seg]) + t0
ax1.plot(t[sp], np.full(len(sp), -5), "|", color="k", ms=8, label="spikes")
ax1.set_xlabel("time [s]"); ax1.set_ylabel("firing rate [Hz]")
ax1.legend(loc="upper right", fontsize=8)
plt.tight_layout(); plt.show()

