import cv2
import os

def extract_frames(video_path, output_dir, frame_gap=5):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ Cannot open video:", video_path)
        return

    count, saved = 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % frame_gap == 0:
            cv2.imwrite(os.path.join(output_dir, f"frame_{saved}.jpg"), frame)
            saved += 1
        count += 1

    cap.release()
    print(f"✅ Extracted {saved} frames from {video_path}")


# ================== DAiSEE PATH ==================
VIDEO_ROOT = "data/raw_videos/DataSet"
FRAME_ROOT = "data/frames"

print("Scanning videos recursively...")

for root, dirs, files in os.walk(VIDEO_ROOT):
    for file in files:
        if file.endswith(".avi"):
            video_path = os.path.join(root, file)
            video_id = file.replace(".avi", "")
            out_dir = os.path.join(FRAME_ROOT, video_id)
            extract_frames(video_path, out_dir)
