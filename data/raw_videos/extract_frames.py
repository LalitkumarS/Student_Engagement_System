import cv2
import os

VIDEO_ROOT = "data/raw_videos/DataSet"
FRAME_ROOT = "data/frames"

print("=== DEBUG START ===")
print("Current working directory:", os.getcwd())
print("Video root exists:", os.path.exists(VIDEO_ROOT))

if os.path.exists(VIDEO_ROOT):
    print("Contents of VIDEO_ROOT:", os.listdir(VIDEO_ROOT))
else:
    print("VIDEO_ROOT path is WRONG")

os.makedirs(FRAME_ROOT, exist_ok=True)

def extract_frames(video_path, output_dir, frame_gap=5):
    print(f"Opening video: {video_path}")
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ FAILED to open video")
        return

    os.makedirs(output_dir, exist_ok=True)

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
    print(f"✅ Extracted {saved} frames to {output_dir}")

for split in ["Train", "Validation", "Test"]:
    split_path = os.path.join(VIDEO_ROOT, split)
    print(f"\nChecking split folder: {split_path}")

    if not os.path.exists(split_path):
        print("❌ Split folder does not exist")
        continue

    videos = os.listdir(split_path)
    print(f"Files found: {videos[:5]} ... (total {len(videos)})")

    for video in videos:
        if video.lower().endswith(".avi"):
            video_id = video.replace(".avi", "")
            video_path = os.path.join(split_path, video)
            out_dir = os.path.join(FRAME_ROOT, video_id)
            extract_frames(video_path, out_dir)

print("=== DEBUG END ===")
