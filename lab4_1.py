import cv2
import numpy as np
import matplotlib.pyplot as plt

# Đọc ảnh xám
img = cv2.imread("roi.jpg", cv2.IMREAD_GRAYSCALE)

# =========================
# 1. HISTOGRAM TỰ VIẾT (20 bins)
# =========================
bins = 20
bin_width = 256 / bins
hist_manual = np.zeros(bins, dtype=int)

for pixel in img.flatten():
    idx = min(int(pixel / bin_width), bins - 1)
    hist_manual[idx] += 1

# =========================
# 2. HISTOGRAM DÙNG OPENCV
# =========================
hist_cv = cv2.calcHist(
    [img],      # ảnh
    [0],        # kênh xám
    None,       # không mask
    [bins],     # số bin
    [0, 256]    # khoảng giá trị
)

hist_cv = hist_cv.flatten()  # chuyển về 1D cho dễ vẽ

# =========================
# 3. VẼ SO SÁNH
# =========================
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.bar(range(bins), hist_manual)
plt.title("Histogram 20 bins (From Scratch)")
plt.xlabel("Bin")
plt.ylabel("Pixel count")

plt.subplot(1,2,2)
plt.bar(range(bins), hist_cv)
plt.title("Histogram 20 bins (cv2.calcHist)")
plt.xlabel("Bin")
plt.ylabel("Pixel count")

plt.tight_layout()
plt.show()
