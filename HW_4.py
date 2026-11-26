import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate

np.random.seed(4)
dt = 0.001   # 1 ms bins [s]

# ---- Poisson generator from HW3 (unchanged) ----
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

