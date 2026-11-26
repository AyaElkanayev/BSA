import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate

np.random.seed(4)
dt = 0.001   # 1 ms bins [s]

def generatePoiSpikes(r, dt, totalSize, tRef=0):
    spikeTrain = np.flatnonzero(np.random.rand(totalSize) < r * dt) * (dt * 1000)  # in ms
    if tRef == 0:
        return spikeTrain
    kept = []
    tLast = -np.inf
    for t in spikeTrain:
        Last = t - tLast       # ms
        if Last <= tRef * 1000:
            continue
        if np.random.rand() < min(1, Last / 5):
            kept.append(t)
            tLast = t
    return np.array(kept)

def toBinary(spikes_ms, n):
    x = np.zeros(n)
    x[spikes_ms.astype(int)] = 1      # spike times are whole ms -> bin index
    return x

def xcorr(a, b, maxLag):
    # c[k] = number of spike pairs with b firing k ms after a,  k = -maxLag..maxLag
    c = correlate(b, a, method="fft")
    mid = len(a) - 1
    return np.arange(-maxLag, maxLag + 1), np.round(c[mid - maxLag: mid + maxLag + 1])


# Q1

# 1a
T = 100   # total time in seconds
n = int(T / dt)
t = np.arange(n) * dt
r0, a, f = 30, 25, 8        # Hz
rOsc = r0 + a * np.sin(2 * np.pi * f * t)

spikes = generatePoiSpikes(rOsc, dt, n, tRef=0.001)
N = len(spikes)
print(N, "spikes, mean rate =", N / T, "Hz")

x = toBinary(spikes, n)
lags, C = xcorr(x, x, 1000)
lags, C = lags[lags >= 0], C[lags >= 0]   # right side only
C[0] -= N                                 # remove the center peak (each spike paired with itself)

rate = C / (N * dt)                       # ii
meanRate = N / T
unbiased = rate - meanRate                # iii
prob = rate * dt                          # iv

fig, axs = plt.subplots(4, 1, figsize=(10, 11), sharex=True)
titles = ["i. Spike count", "ii. Firing rate [spikes/s]", "iii. mean rate [spikes/s]", "iv. Probability"]
for ax, y, title in zip(axs, [C, rate, unbiased, prob], titles):
    ax.bar(lags, y, width=1, color="k")
    ax.set_title(title, loc="left")
axs[-1].set_xlabel("Lag [ms]")
plt.tight_layout()
plt.show()


# 1c
T = 100
n = int(T / dt)
burstStarts = np.random.rand(n) < 1.5 * dt               # ~1.5 bursts per second
inBurst = np.convolve(burstStarts, np.ones(30))[:n] > 0  # each burst lasts 30 ms
rBurst = np.where(inBurst, 400, 1)                 # 400 Hz in a burst, 1 Hz otherwise

burstSpikes = generatePoiSpikes(rBurst, dt, n, tRef=0.001)
print(len(burstSpikes), "spikes")

fig, axs = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
axs[0].plot(rBurst[:10000], color="gray"); axs[0].set_ylabel("r(t) [Hz]")
axs[1].eventplot(burstSpikes[burstSpikes < 10000], colors="k"); axs[1].set_yticks([])
axs[1].set_xlabel("Time [ms]"); axs[0].set_title("Bursty neuron – first 10 s", loc="left")
plt.tight_layout()
plt.show()


# 1d
isi = np.diff(burstSpikes)
print("CV =", round(isi.std() / isi.mean(), 2))
plt.figure(figsize=(7, 4))
plt.hist(isi, bins=np.logspace(0.2, 3.5, 40), color="k")
plt.xscale("log")
plt.xlabel("ISI [ms] (log scale)"); plt.ylabel("Count"); plt.title("ISI histogram", loc="left")
plt.show()


# Q2

# 2a
T = 60
n = int(T / dt)
gen = generatePoiSpikes(10, dt, n, tRef=0.001)
print(len(gen), "generator spikes")

#2b
def makePair(gen, n, delay=1, mode="excite", dur=5):
    # delay and dur in ms. Rate is changed for `dur` ms, starting `delay` ms after each generator spike
    kernel = np.r_[np.zeros(delay), np.ones(dur)]
    affected = np.convolve(toBinary(gen, n), kernel)[:n] > 0
    if mode == "excite":
        r = np.where(affected, 250, 30)
    else:
        r = np.where(affected, 0, 80)
    A = generatePoiSpikes(r, dt, n, tRef=0.001)
    B = generatePoiSpikes(r, dt, n, tRef=0.001)
    return A, B


# 2c
fig, axs = plt.subplots(2, 2, figsize=(12, 7))
for col, mode in enumerate(["excite", "inhibit"]):
    A, B = makePair(gen, n, delay=1, mode=mode)
    lags, cAB = xcorr(toBinary(A, n), toBinary(B, n), 50)
    lags, cGA = xcorr(toBinary(gen, n), toBinary(A, n), 50)

    axs[0, col].bar(lags, cAB / (len(A) * dt), width=1, color="k")
    axs[0, col].set_title(f"{mode}: A vs B", loc="left")
    axs[1, col].bar(lags, cGA / (len(gen) * dt), width=1, color="gray")
    axs[1, col].set_title(f"{mode}: generator vs A (check)", loc="left")
    for ax in axs[:, col]:
        ax.set_xlabel("Lag [ms]"); ax.set_ylabel("Rate [spikes/s]")
axs[0, 1].set_ylim(50, None)   # zoom in: the inhibition peak is small
plt.tight_layout()
plt.show()

# ----------------------------------------------------------------------------
T = 600
n = int(T / dt)
genLong = generatePoiSpikes(10, dt, n, tRef=0.001)
A, B = makePair(genLong, n, delay=1, mode="inhibit")
lags, c = xcorr(toBinary(A, n), toBinary(B, n), 50)

plt.figure(figsize=(8, 3))
plt.bar(lags, c / (len(A) * dt), width=1, color="k")
plt.ylim(55, None)
plt.xlabel("Lag [ms]"); plt.ylabel("Rate [spikes/s]"); plt.title("inhibit, 600 s: A vs B", loc="left")
plt.show()