import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

data = np.loadtxt('Vibrotactile_detection_S1.csv', delimiter=',', skiprows=1)
amp, report, rate = data[:, 1], data[:, 3], data[:, 4]

amps = np.unique(amp)        # 0, 4.6, 9, 17.6, 34.6
stim_amps = amps[1:]         # without 0
r0 = rate[amp == 0]          # firing rates on no-stimulus trials

p_yes = [report[amp == a].mean() for a in amps]

plt.plot(amps, p_yes, 'o-k')
plt.xlabel('Amplitude (µm)'); plt.ylabel('P("present")'); plt.title('Psychometric curve')
plt.show()
print(np.round(p_yes, 2))

auc = []
for a in stim_amps:
    ra = rate[amp == a]
    thresholds = np.r_[np.inf, np.sort(rate)[::-1], -np.inf]   # high to low
    hit = [np.mean(ra >= z) for z in thresholds]
    fa  = [np.mean(r0 >= z) for z in thresholds]
    auc.append(np.trapezoid(hit, fa))                           # used in part c
    plt.plot(fa, hit, label=f'{a} µm')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False alarm rate'); plt.ylabel('Hit rate'); plt.title('ROC curves')
plt.legend(); plt.show()

print('AUC:', np.round(auc, 3))

plt.plot(amps, p_yes, 'o-k', label='Psychometric')
plt.plot(stim_amps, auc, 's-', label='Neurometric (ROC AUC)')
plt.xlabel('Amplitude (µm)'); plt.ylabel('Probability'); plt.legend()
plt.show()

rng = np.random.default_rng(0)
p_2afc = []
for a in stim_amps:
    present = rng.choice(rate[amp == a], 1000)
    absent  = rng.choice(r0, 1000)
    p_2afc.append(np.mean(present > absent) + 0.5 * np.mean(present == absent))   # ties = coin flip

print('2AFC:', np.round(p_2afc, 3))
plt.plot(amps, p_yes, 'o-k', label='Psychometric')
plt.plot(stim_amps, auc, 's-', label='ROC AUC')
plt.plot(stim_amps, p_2afc, '^--', label='2AFC')
plt.xlabel('Amplitude (µm)'); plt.ylabel('Probability'); plt.legend()
plt.show()

p_lrt = []
for a in stim_amps:
    ra = rate[amp == a]
    LR = lambda r: norm.pdf(r, ra.mean(), ra.std()) / norm.pdf(r, r0.mean(), r0.std())
    hit = np.mean(LR(ra) > 1)     # stimulus trials called "present"
    cr  = np.mean(LR(r0) <= 1)    # no-stimulus trials called "absent"
    p_lrt.append((hit + cr) / 2)

print('LRT:', np.round(p_lrt, 3))
plt.plot(amps, p_yes, 'o-k', label='Psychometric')
plt.plot(stim_amps, auc, 's-', label='ROC AUC')
plt.plot(stim_amps, p_2afc, '^--', label='2AFC')
plt.plot(stim_amps, p_lrt, 'D-', label='LRT')
plt.xlabel('Amplitude (µm)'); plt.ylabel('Probability'); plt.legend()
plt.show()