import cv2
import os
import numpy as np
import mediapipe as mp

# --- CONFIG ---
DATA_DIR = "gesture_image_preprocessed_data"
# --------------

print("--- STARTING DEBUG SCRIPT ---")

# 1. Check where Python is currently running
cwd = os.getcwd()
print(f"📂 Current Working Directory: {cwd}")

# 2. Check full path to data
full_path = os.path.join(cwd, DATA_DIR)
print(f"🔍 Looking for data folder at: {full_path}")

if not os.path.exists(DATA_DIR):
    print("\n❌ CRITICAL ERROR: Folder not found!")
    print(f"   The script expects a folder named '{DATA_DIR}' inside '{cwd}'")
    print("   👉 ACTION: Move your Python file effectively NEXT TO the 'gesture_image_preprocessed_data' folder.")
    exit()
else:
    print("✅ Data folder found.")

# 3. Check for Class folders
labels = sorted(os.listdir(DATA_DIR))
# Filter out hidden files like .DS_Store
labels = [l for l in labels if not l.startswith('.')]

print(f"📂 Classes found inside: {labels}")

if len(labels) == 0:
    print("❌ ERROR: Data folder is empty! No A, B, C folders found.")
    exit()

# Setup MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5 # Lowered slightly for better detection
)

X = []
y = []
total_images_checked = 0
hands_detected = 0

print("\n--- PROCESSING IMAGES ---")

for label_index, label in enumerate(labels):
    folder = os.path.join(DATA_DIR, label)
    
    if not os.path.isdir(folder):
        continue
        
    # Check images in this folder
    images = os.listdir(folder)
    print(f"   Processing Class '{label}': found {len(images)} files.")
    
    if len(images) == 0:
        print(f"   ⚠️ WARNING: Class '{label}' is empty.")
        continue

    for img_name in images:
        total_images_checked += 1
        img_path = os.path.join(folder, img_name)
        
        # Try reading image
        img = cv2.imread(img_path)
        if img is None:
            print(f"      ❌ Failed to read image: {img_name}")
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        if results.multi_hand_landmarks:
            hands_detected += 1
            landmarks = results.multi_hand_landmarks[0]
            row = []
            for lm in landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])
            
            X.append(row)
            y.append(label_index)
            
            # Print success for first image of every class only (to keep log clean)
            if hands_detected % 50 == 0:
                print(f"      ✅ Captured {hands_detected} hands so far...")

print("\n--- FINAL REPORT ---")
print(f"Total Images Scanned: {total_images_checked}")
print(f"Hands Successfully Detected: {hands_detected}")

if hands_detected == 0:
    print("❌ ERROR: No hands were detected in any images.")
    print("   👉 Check: Are your images valid? Do they clearly show a hand?")
    print("   👉 Check: Is the lighting very dark?")
else:
    X = np.array(X)
    y = np.array(y)
    np.save("X.npy", X)
    np.save("y.npy", y)
    print(f"✅ SUCCESS: Saved X.npy (shape {X.shape}) and y.npy")