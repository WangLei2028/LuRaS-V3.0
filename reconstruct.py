from base import *
from drizzle.resample import Drizzle
from scipy.fft import rfft2, irfft2, fftfreq, rfftfreq
from inspect import signature
from scipy.signal import fftconvolve


def peaks(img, n, scale, limit=13):
    y, x = np.indices(img.shape)
    x = x - img.shape[1] // 2
    y = y - img.shape[0] // 2
    sm = gaussian_filter(img, 0.4 * scale)
    sel = (sm == maximum_filter(sm, 3)) & (np.hypot(x, y) < limit)
    loc = np.argsort(-sm[sel])[:n]
    return np.stack([x[sel][loc] / scale, y[sel][loc] / scale, sm[sel][loc]], 1)
