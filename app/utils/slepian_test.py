from matplotlib import pyplot as plt
from scipy.signal.windows import dpss
import numpy as np

length = 1024
profile =  0.2*np.random.standard_normal(length)
profile_fft =  (np.fft.rfft(profile))
kmax = 5
finestre, autoValori = dpss(1024, 3, Kmax=kmax, return_ratios=True)

freq = np.linspace(1,513,513)
psd = np.zeros(np.shape(profile_fft))
psd_filtered = np.zeros(np.shape(profile_fft))
sig2 = 4
Lc = 1 / 20
Nl = 0.3
alpha = 1.5
a = 1
y = (Lc * sig2 / (1 + a * (freq * Lc) ** 2) ** (0.5 + alpha)) + np.abs(Nl)
cnt = 0
cnt0 = 0
for n in range(600):
    cnt0 += 1
    profile =  0.2*np.random.standard_normal(length)
    profile_fft = np.fft.rfft(profile)
    PSD = np.abs(profile_fft * y) ** 2 / length
    psd = psd + PSD
    for m in range(kmax):
        profile_filtered = profile*finestre.T[:,m]
        profile_filtered_fft =  np.fft.rfft(profile_filtered)
        PSD_filtered = np.abs(profile_filtered_fft * y) ** 2
        psd_filtered = psd_filtered + PSD_filtered
        cnt += 1

#plt.hist(profile,bins=np.linspace(-4,4,100))
plt.loglog(psd/cnt0)
plt.loglog(psd_filtered/cnt)
plt.show()

