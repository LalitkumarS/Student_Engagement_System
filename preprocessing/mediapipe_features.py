import cv2
import mediapipe as mp
import numpy as np
import os

# ================== MEDIAPIPE INITIALIZATION ==================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True
)
# =============================================================


# ================== HEAD POSE UTILS (ADDED) ==================
def get_head_pose(landmarks, img_w, img_h):
    # Selected stable landmarks
    idxs = [33, 263, 1, 61, 291, 199]

    face_2d = []
    face_3d = []

    for idx in idxs:
        lm = landmarks[idx]
        x, y = int(lm.x * img_w), int(lm.y * img_h)
        face_2d.append([x, y])
        face_3d.append([x, y, lm.z])

    face_2d = np.array(face_2d, dtype=np.float64)
    face_3d = np.array(face_3d, dtype=np.float64)

    focal_length = img_w
    cam_matrix = np.array([
        [focal_length, 0, img_w / 2],
        [0, focal_length, img_h / 2],
        [0, 0, 1]
    ])

    dist_coeffs = np.zeros((4, 1))

    success, rot_vec, trans_vec = cv2.solvePnP(
        face_3d, face_2d, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    rmat, _ = cv2.Rodrigues(rot_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    pitch, yaw, roll = angles
    return np.array([pitch, yaw, roll, *trans_vec.flatten()])
# =============================================================


def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

    h, w = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(img_rgb)

    if not res.multi_face_landmarks:
        return None

    feats = []
    landmarks = res.multi_face_landmarks[0].landmark

    # ===== LANDMARK FEATURES (UNCHANGED) =====
    for lm in landmarks:
        feats.extend([lm.x, lm.y, lm.z])

    # ===== HEAD POSE FEATURES (ADDED) =====
    head_pose = get_head_pose(landmarks, w, h)
    feats.extend(head_pose.tolist())

    return np.array(feats)


def video_to_feature(frame_dir, save_path, max_frames=30):
    features = []

    # frame skipping kept (every 2nd frame)
    for frame in sorted(os.listdir(frame_dir))[::2]:
        feat = extract_features(os.path.join(frame_dir, frame))
        if feat is not None:
            features.append(feat)

    if len(features) == 0:
        return

    features = np.array(features)

    # frame-to-frame motion
    diffs = np.linalg.norm(np.diff(features, axis=0), axis=1)
    top_idx = np.argsort(diffs)[-max_frames:]

    seq_feat = features[top_idx]

    # ===== FIXED LENGTH SEQUENCE (UNCHANGED) =====
    if len(seq_feat) >= max_frames:
        seq_feat = seq_feat[:max_frames]
    else:
        pad = np.zeros((max_frames - len(seq_feat), seq_feat.shape[1]))
        seq_feat = np.vstack([seq_feat, pad])

    np.save(save_path, seq_feat)


# ================== PATHS ==================
FRAME_ROOT = "data/frames"
FEATURE_ROOT = "data/features"
os.makedirs(FEATURE_ROOT, exist_ok=True)

for video_id in os.listdir(FRAME_ROOT):
    frame_dir = os.path.join(FRAME_ROOT, video_id)
    save_path = os.path.join(FEATURE_ROOT, video_id + ".npy")
    video_to_feature(frame_dir, save_path)
