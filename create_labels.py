import os

# Point this to your image folder again
DATA_DIR = "gesture_image_preprocessed_data"

# Get the folder names (0, 1, 2, ... A, B, C ...)
labels = sorted(os.listdir(DATA_DIR))

# Save them to a text file
with open("labels.txt", "w") as f:
    for label in labels:
        f.write(label + "\n")

print(f"✅ Created labels.txt with {len(labels)} classes.")