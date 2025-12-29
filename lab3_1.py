import numpy as np

# Negative
def negative(img):
    return 255 - img
  
# Log transform
def log_transform(img, c=1):
    return c * np.log(1 + img)

# Power-law (Gamma)
def gamma_correction(img, gamma=1.0):
    return 255 * (img / 255) ** gamma

# Piecewise linear (Contrast stretching)
def contrast_stretch(img, r1, s1, r2, s2):
    out = np.zeros_like(img, dtype=float)
    out[img <= r1] = (s1 / r1) * img[img <= r1]
    mask = (img > r1) & (img <= r2)
    out[mask] = ((s2 - s1) / (r2 - r1)) * (img[mask] - r1) + s1
    out[img > r2] = ((255 - s2) / (255 - r2)) * (img[img > r2] - r2) + s2
    return out.astype(np.uint8)