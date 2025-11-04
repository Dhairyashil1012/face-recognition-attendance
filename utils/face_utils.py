# utils/face_utils.py
import numpy as np
import cv2
from deepface import DeepFace
import json
from utils.db import get_users, add_user, add_attendance
import os

# Optional FAISS import
try:
    import faiss
    _FAISS_AVAILABLE = True
except Exception:
    _FAISS_AVAILABLE = False

DETECTOR_BACKEND = 'retinaface'
MODEL_NAME = 'ArcFace'
THRESHOLD = 0.65  # tune per your test

# In-memory index and mapping
_faiss_index = None
_names_list = []
_embeddings_list = None  # numpy array NxD

def load_user_db():
    """Load users from DB and build embeddings list (numpy)."""
    global _names_list, _embeddings_list
    users = get_users()
    names = []
    embeddings = []
    for u in users:
        names.append(u.name)
        emb = np.array(json.loads(u.embedding))
        embeddings.append(emb.astype(np.float32))
    _names_list = names
    _embeddings_list = np.vstack(embeddings) if embeddings else np.array([], dtype=np.float32).reshape(0,512)
    return _names_list, _embeddings_list

def _build_faiss_index():
    """Build FAISS index from loaded embeddings."""
    global _faiss_index, _embeddings_list, _names_list
    if not _FAISS_AVAILABLE or _embeddings_list.size == 0:
        _faiss_index = None
        return

    dim = _embeddings_list.shape[1]
    # normalize for cosine (inner product on normalized vectors)
    xb = _embeddings_list.copy()
    faiss.normalize_L2(xb)
    index = faiss.IndexFlatIP(dim)  # inner product on normalized vectors
    index.add(xb)
    _faiss_index = index

def rebuild_index():
    """Helper to reload DB and rebuild index after user add/delete."""
    load_user_db()
    _build_faiss_index()

# cosine fallback
def cosine_sim(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def _search_embedding(emb, top_k=1):
    """Return (indices, scores) using FAISS if available else numpy search"""
    global _faiss_index, _embeddings_list
    if _faiss_index is not None:
        e = emb.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(e)
        D, I = _faiss_index.search(e, top_k)  # D = inner product scores
        return I[0].tolist(), D[0].tolist()
    else:
        if _embeddings_list.size == 0:
            return [], []
        sims = np.dot(_embeddings_list, emb) / ((np.linalg.norm(_embeddings_list, axis=1) * np.linalg.norm(emb)) + 1e-10)
        idx_sorted = np.argsort(-sims)  # descending
        top_idx = idx_sorted[:top_k].tolist()
        top_scores = sims[top_idx].tolist()
        return top_idx, top_scores

def recognize_frame(frame, mark_att=True):
    """
    Detect faces in frame, compute embeddings, search index or fallback,
    annotate frame and mark attendance for recognized names.
    Returns annotated frame and list of recognized names.
    """
    global _names_list
    recognized = []
    try:
        detections = DeepFace.extract_faces(frame, detector_backend=DETECTOR_BACKEND, enforce_detection=False)
        for face in detections:
            x, y, w, h = face["facial_area"].values()
            x, y, w, h = max(0, x), max(0, y), max(0, w), max(0, h)
            face_crop = frame[y:h, x:w]
            if face_crop.size == 0:
                continue

            emb = DeepFace.represent(img_path=face_crop, model_name=MODEL_NAME, enforce_detection=False)[0]["embedding"]
            emb = np.array(emb).astype(np.float32)

            idxs, scores = _search_embedding(emb, top_k=1)
            if len(idxs) == 0:
                name = "Unknown"
            else:
                best_idx = idxs[0]
                best_score = scores[0]
                # depending on FAISS (inner product normalized) or numpy (cosine), threshold applies
                if best_score >= THRESHOLD:
                    name = _names_list[best_idx]
                    recognized.append(name)
                    if mark_att:
                        add_attendance(name)
                else:
                    name = "Unknown"

            # annotate on frame (BGR expected by streamlit/displayers)
            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
            cv2.putText(frame, f"{name}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    except Exception as e:
        print("Recognition error:", e)
    return frame, recognized

def create_user_from_image(name, image_bgr, save_image_dir="known_faces"):
    """
    Save image, compute embedding, store to DB, and rebuild index.
    """
    os.makedirs(save_image_dir, exist_ok=True)
    image_path = os.path.join(save_image_dir, f"{name}.jpg")
    cv2.imwrite(image_path, image_bgr)
    # compute embedding: ensure image format correct for DeepFace
    emb = DeepFace.represent(img_path=image_bgr, model_name=MODEL_NAME, enforce_detection=True)[0]["embedding"]
    emb = np.array(emb).astype(np.float32)
    add_user(name, emb, image_path)
    # reload and rebuild index
    rebuild_index()
    return True

# Initialize on import
rebuild_index()
