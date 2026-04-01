import os

folder = "data/ai"

images = os.listdir(folder)

limit = 300

for file in images[limit:]:
    os.remove(os.path.join(folder, file))

print("Dataset limited to 300 images.")