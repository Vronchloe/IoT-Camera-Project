import os
from PIL import Image

folder = "data/ai"

valid_ext = (".jpg", ".jpeg", ".png")

images = os.listdir(folder)

count = 0
removed = 0

for file in images:
    path = os.path.join(folder, file)

    if not file.lower().endswith(valid_ext):
        os.remove(path)
        removed += 1
        continue

    try:
        img = Image.open(path)
        img.verify()
    except:
        os.remove(path)
        removed += 1
        continue

    count += 1

print("Valid images:", count)
print("Removed:", removed)