import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

base_folder = "image_manipulation_project"
original_folder = os.path.join(base_folder, "original_images")
output_folder = os.path.join(base_folder, "output_images")

os.makedirs(original_folder, exist_ok=True)
os.makedirs(output_folder, exist_ok=True)

image_path = os.path.join(original_folder, "sample.jpg")
image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found.")
    exit()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")
plt.show()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")
plt.show()

cv2.imwrite(os.path.join(output_folder, "grayscale.jpg"), gray)

h, w = image.shape[:2]
crop = image[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)]
crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

plt.imshow(crop_rgb)
plt.title("Cropped Image")
plt.axis("off")
plt.show()

cv2.imwrite(os.path.join(output_folder, "cropped.jpg"), crop)

center = (w // 2, h // 2)
matrix = cv2.getRotationMatrix2D(center, 45, 1.0)
rotated = cv2.warpAffine(image, matrix, (w, h))
rotated_rgb = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)

plt.imshow(rotated_rgb)
plt.title("Rotated 45 Degrees")
plt.axis("off")
plt.show()

cv2.imwrite(os.path.join(output_folder, "rotated.jpg"), rotated)

brightness = cv2.convertScaleAbs(image, alpha=1.2, beta=40)
brightness_rgb = cv2.cvtColor(brightness, cv2.COLOR_BGR2RGB)

plt.imshow(brightness_rgb)
plt.title("Brightness Increased")
plt.axis("off")
plt.show()

cv2.imwrite(os.path.join(output_folder, "background.png"), brightness)

print("All edited images saved successfully.")