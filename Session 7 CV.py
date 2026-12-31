import cv2
import numpy as np
import matplotlib.pyplot as plt

# Create a sample colour image
img = np.zeros((80, 120, 3), dtype=np.uint8)

cv2.rectangle(img, (10, 10), (45, 60), (0, 0, 255), -1)
cv2.circle(img, (80, 40), 25, (0, 255, 0), -1)
cv2.line(img, (0, 79), (119, 0), (255, 0, 0), 3)

# Experiment 1: Resizing and Interpolation
nearest = cv2.resize(img, (480, 320),
                     interpolation=cv2.INTER_NEAREST)

bilinear = cv2.resize(img, (480, 320),
                      interpolation=cv2.INTER_LINEAR)

bicubic = cv2.resize(img, (480, 320),
                     interpolation=cv2.INTER_CUBIC)

images = [img, nearest, bilinear, bicubic]
titles = ['Original', 'Nearest', 'Bilinear', 'Bicubic']

plt.figure(figsize=(12, 4))

for j in range(4):
    plt.subplot(1, 4, j + 1)
    plt.imshow(cv2.cvtColor(images[j], cv2.COLOR_BGR2RGB))
    plt.title(titles[j])
    plt.axis('off')

plt.tight_layout()

# Experiment 2: Colour Channel Separation
b, g, r = cv2.split(img)

plt.figure(figsize=(10, 6))

channels = [r, g, b]
colors = ['red', 'green', 'blue']

for j in range(3):
    plt.subplot(2, 3, j + 1)
    plt.imshow(channels[j], cmap='gray', vmin=0, vmax=255)
    plt.title(colors[j] + ' channel')
    plt.axis('off')

    plt.subplot(2, 3, j + 4)
    plt.hist(channels[j].ravel(), bins=256,
             range=(0, 256), color=colors[j])
    plt.title(colors[j] + ' histogram')

plt.tight_layout()
plt.show()
