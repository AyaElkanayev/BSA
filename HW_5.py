
import numpy as np, scipy.io as sio, matplotlib.pyplot as plt

# one row per trial, spike times in ms
def load(f):
    return [r[~np.isnan(r)] for r in sio.loadmat(f)['spike_times_ms']]
neurons = [load('sig001U.mat'), load('sig002U.mat')]
names, colors = ['Neuron 1', 'Neuron 2'], ['tab:blue', 'tab:red']
nTr = len(neurons[0])

def bin_spikes(trials, bw):            # trials x bins matrix of spike count
    edges = np.arange(-500, 501, bw)
    return np.array([np.histogram(r, edges)[0] for r in trials]), edges[:-1] + bw / 2

# 1a
for k, tr in enumerate(neurons):
    plt.figure()
    for i, r in enumerate(tr):
        plt.plot(r, np.full(len(r), i), '|', color=colors[k], ms=2)
    plt.axvline(0, color='k'); plt.xlabel('Time (ms)'); plt.ylabel('Trial'); plt.title(names[k])

# 1b
for k, tr in enumerate(neurons):
    M, t = bin_spikes(tr, 10)
    plt.figure(); plt.bar(t, M.mean(0) / 0.010, width=10, color=colors[k])
    plt.xlabel('Time (ms)'); plt.ylabel('Rate (spikes/s)'); plt.title('PSTH ' + names[k])

# 1c
x = np.arange(-40, 41)
kernel = np.exp(-x**2 / (2 * 10**2)); kernel /= kernel.sum()
M1 = [bin_spikes(tr, 1)[0] for tr in neurons]
t = bin_spikes(neurons[0], 1)[1]
rate = [np.convolve(M.mean(0) * 1000, kernel, 'same') for M in M1]

plt.figure()
for k in range(2):
    plt.plot(t, rate[k], color=colors[k], label=names[k])
plt.xlim(-460, 460); plt.legend(); plt.xlabel('Time (ms)'); plt.ylabel('Rate (spikes/s)')

# 1d
base, resp = (t > -450) & (t < 0), (t >= 0) & (t <= 200)
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for k in range(2):
    r = rate[k]; b = r[base].mean(); i = np.argmax(r * resp); peak = r[i]
    print(f'{names[k]}: time to peak {t[i]:.1f} ms, peak {peak:.1f} sp/s, '
          f'baseline {b:.1f} sp/s, peak/baseline {peak / b:.1f}')
    ax[0].plot(t, r / peak, color=colors[k]); ax[0].axvline(t[i], color=colors[k], ls=':')
    ax[1].plot(t, r, color=colors[k])
    ax[2].plot(t, r / b, color=colors[k])
for a, title in zip(ax, ['(i) time to peak: rate / peak', '(ii) absolute amplitude: spikes/s',
                         '(iii) relative amplitude: rate / baseline']):
    a.set_xlim(-100, 300); a.set_title(title); a.set_xlabel('Time (ms)')

# Q2

X, Y = (np.minimum(M, 1) for M in M1)
p1, p2 = X.mean(0), Y.mean(0)                    # PSTHs as spike probabilities
raw = X.T @ Y / nTr                              # P(spike N1 at t1 and N2 at t2)
norm = (raw - np.outer(p1, p2)) / np.sqrt(np.outer(p1 * (1 - p1), p2 * (1 - p2)))  # short way
norm = np.nan_to_num(norm)

W = 10                                           # coincidence band: |t1 - t2| <= 10 ms
band = np.abs(np.subtract.outer(np.arange(1000), np.arange(1000))) <= W

def plot_jpsth(J, title, cmap, vmax, vmin, coinc):
    fig, ax = plt.subplots(2, 2, figsize=(8, 8), gridspec_kw=dict(width_ratios=[1, 4], height_ratios=[1, 4]))
    ax[0, 0].axis('off')
    ax[0, 1].plot(t, rate[0], color=colors[0]); ax[0, 1].set_title(title)
    ax[1, 0].plot(rate[1], t, color=colors[1]); ax[1, 0].invert_xaxis()
    ax[1, 1].imshow(J.T, origin='lower', extent=[-500, 500, -500, 500], cmap=cmap, vmin=vmin, vmax=vmax)
    ax[1, 1].set_xlabel('Neuron 1 time (ms)'); ax[1, 0].set_ylabel('Neuron 2 time (ms)')
    plt.figure(); plt.plot(t, coinc, color='gray', lw=.5)
    plt.plot(t, np.convolve(coinc, kernel, 'same'), 'k')
    plt.xlabel('Time (ms)'); plt.title('Coincidence histogram - ' + title)

plot_jpsth(raw, 'raw JPSTH', 'viridis', np.percentile(raw, 99.8), 0, (raw * band).sum(1))
plot_jpsth(norm, 'normalized JPSTH', 'RdBu_r', .05, -.05, (norm * band).sum(1) / band.sum(1))
plt.show()