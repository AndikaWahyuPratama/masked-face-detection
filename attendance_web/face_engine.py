"""Module: face_engine.py
Fungsi: Pipeline AI Vision Berperforma Tinggi & Presisi Ekstrem:
  1. Deteksi Spasial Masker & Wajah (YOLOv8 Nano CUDA Accelerated)
  2. Ekstraksi Fitur Biometrik Cepat & Hemat VRAM (FaceNet InceptionResnetV1 dengan FP16 AMP & Batched Tensor)
  3. Periocular Dual-Verification & Rich Multi-Template Gallery untuk Masker
  4. Pencocokan Identitas Satu-ke-Satu per Frame (Hungarian Assignment + Ambiguity Margin)
  5. Global Tracker (IoU + Embedding, Hungarian) dengan Identity Lock & Multi-Frame Voting
  6. Face Alignment (koreksi kemiringan kepala via landmark mata MTCNN)
  7. Visualisasi Grafis HUD Elegan & Ringan
"""

import math
from collections import deque, Counter
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import cv2
import torch
from facenet_pytorch import InceptionResnetV1
from ultralytics import YOLO

try:
    from scipy.optimize import linear_sum_assignment   # Hungarian algorithm
except Exception:                                       # pragma: no cover
    linear_sum_assignment = None

try:
    from facenet_pytorch import MTCNN                   # hanya dipakai untuk landmark mata (alignment)
except Exception:                                       # pragma: no cover
    MTCNN = None

# ------------------------------------------------------------------------------
# PARAMETER PENGENALAN (dikalibrasi dari data proyek: genuine 0.38–0.69,
# impostor tanpa masker >= 1.08, impostor bermasker >= 0.88)
# ------------------------------------------------------------------------------
DEFAULT_DISTANCE_THRESHOLD = 0.72   # batas jarak wajah tanpa masker (slider "Toleransi Jarak Biometrik")
MASKED_EXTRA_TOLERANCE = 0.08       # wajah bermasker: batas = batas_tanpa_masker + 0.08 ...
MASKED_MAX_THRESHOLD = 0.85         # ... namun maksimal 0.85
AMBIGUITY_MARGIN_UNMASKED = 0.07    # selisih minimal kandidat #1 vs #2 agar tidak dianggap ragu
AMBIGUITY_MARGIN_MASKED = 0.10
RECOG_MIN_FACE_PX = 60              # wajah lebih kecil dari ini tidak diberi nama (hanya dicek maskernya)
ID_HISTORY_LEN = 9                  # panjang riwayat voting identitas per track
LOCK_MIN_VOTES = 3                  # suara minimal untuk mengunci identitas pada track
SWITCH_MIN_VOTES = 5                # suara minimal kandidat lain untuk mengganti identitas terkunci
FAST_LOCK_RATIO = 0.70              # jarak <= 70% batas -> langsung dikunci (sangat yakin)
TRACK_EMB_GATE = 1.00               # pergeseran embedding > ini = orang berbeda (tidak boleh satu track)
ALIGN_MIN_ROLL_DEG = 8.0            # koreksi kemiringan hanya jika kepala miring >= 8 derajat
ALIGN_MAX_ROLL_DEG = 40.0
ALIGN_ON_CPU = False                # alignment ~40 ms/wajah di CPU -> default hanya aktif saat ada GPU
STATUS_VERIFYING = "Memverifikasi..."
STATUS_TOO_FAR = "Terlalu jauh"
STATUS_GUEST = "Tamu / Belum Terdaftar"

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "paket_hasil"

# Mapping kelas resmi FMLD
CLASSES = ["masked_face", "unmasked_face", "incorrectly_masked_face"]

# Skema Warna & Label UI Modern (Format BGR untuk OpenCV)
# 0: Masker Benar -> Emerald Green (80, 200, 50)
# 1: Tanpa Masker -> Crimson Red (60, 60, 235)
# 2: Masker Melorot -> Amber Orange (20, 160, 245)
CLASS_METADATA = {
    0: {
        "label": "MASKER BENAR",
        "compliance": "PATUH",
        "color_bgr": (80, 200, 50),
        "badge_icon": "PATUH"
    },
    1: {
        "label": "TANPA MASKER",
        "compliance": "MELANGGAR",
        "color_bgr": (60, 60, 235),
        "badge_icon": "MELANGGAR"
    },
    2: {
        "label": "MASKER MELOROT",
        "compliance": "MELANGGAR",
        "color_bgr": (20, 160, 245),
        "badge_icon": "MELANGGAR"
    }
}

class FaceEngine:
    def __init__(self, yolo_model_path: Optional[str] = None):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"[FaceEngine] Hardware akselerasi aktif: {self.device}")
        
        # Prioritas pemilihan model bobot terbaik
        if yolo_model_path and Path(yolo_model_path).exists():
            chosen_yolo = Path(yolo_model_path)
        else:
            v8s_path = MODELS_DIR / "masked_face_yolov8s_best.pt"
            v8n_path = MODELS_DIR / "masked_face_yolov8n_best.pt"
            if v8s_path.exists():
                chosen_yolo = v8s_path
            elif v8n_path.exists():
                chosen_yolo = v8n_path
            else:
                chosen_yolo = "yolov8n.pt"
                
        self.yolo_path = str(chosen_yolo)
        print(f"[FaceEngine] Memuat arsitektur YOLOv8 MFD: {self.yolo_path}")
        self.yolo_model = YOLO(self.yolo_path)
        
        # Muat FaceNet InceptionResnetV1 pada CUDA
        print("[FaceEngine] Memuat FaceNet InceptionResnetV1 biometrik engine...")
        self.facenet = InceptionResnetV1(pretrained="vggface2", classify=False).eval().to(self.device)
        
        # MTCNN ringan khusus landmark mata (face alignment). Bobotnya sudah dibundel di facenet-pytorch.
        self.aligner = None
        if MTCNN is not None:
            try:
                self.aligner = MTCNN(keep_all=True, select_largest=True, post_process=False,
                                     min_face_size=40, device=self.device)
            except Exception as e:
                print(f"[FaceEngine] Alignment dinonaktifkan: {e}")
        self.align_live = self.aligner is not None and (torch.cuda.is_available() or ALIGN_ON_CPU)
        print(f"[FaceEngine] Face alignment: registrasi={'aktif' if self.aligner else 'nonaktif'}, "
              f"live={'aktif' if self.align_live else 'nonaktif'}")
        
        # Global Tracker (IoU + Embedding) dengan Identity Lock
        self.tracks = []  # list of track dicts
        self._next_track_id = 1
        self._user_cache_key = None
        self._user_cache = ([], [])

    @staticmethod
    def _compute_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
        """Menghitung Intersection over Union (IoU) antar dua bounding box untuk temporal tracking."""
        xA = max(b1[0], b2[0])
        yA = max(b1[1], b2[1])
        xB = min(b1[2], b2[2])
        yB = min(b1[3], b2[3])
        inter = max(0, xB - xA) * max(0, yB - yA)
        area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        union = area1 + area2 - inter
        return (inter / union) if union > 0 else 0.0

    @staticmethod
    def crop_face_square(img: np.ndarray, bbox: Tuple[int, int, int, int], margin: float = 0.15) -> np.ndarray:
        """Membuat potongan wajah persegi 1:1 simetris dengan margin proporsional.
        Menghilangkan distorsi rasio aspek yang merusak akurasi FaceNet.
        """
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        size = int(max(w, h) * (1.0 + 2.0 * margin))
        
        h_img, w_img = img.shape[:2]
        nx1 = cx - size // 2
        ny1 = cy - size // 2
        nx2 = nx1 + size
        ny2 = ny1 + size
        
        pad_left = max(0, -nx1)
        pad_top = max(0, -ny1)
        pad_right = max(0, nx2 - w_img)
        pad_bottom = max(0, ny2 - h_img)
        
        if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
            padded = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REFLECT_101)
            crop = padded[ny1 + pad_top : ny2 + pad_top, nx1 + pad_left : nx2 + pad_left]
        else:
            crop = img[ny1:ny2, nx1:nx2]
            
        return crop

    # --------------------------------------------------------------------------
    # FACE ALIGNMENT (E): luruskan kemiringan kepala berdasarkan posisi kedua mata
    # --------------------------------------------------------------------------
    def align_crops(self, crops: List[np.ndarray]) -> List[np.ndarray]:
        """Putar setiap crop agar garis kedua mata horizontal. Crop yang gagal dideteksi dikembalikan apa adanya."""
        if self.aligner is None or not crops:
            return crops
        size = 160
        out = list(crops)
        idx_valid, batch = [], []
        for i, c in enumerate(crops):
            if c is not None and c.size > 0 and c.shape[0] >= 40 and c.shape[1] >= 40:
                batch.append(cv2.cvtColor(cv2.resize(c, (size, size)), cv2.COLOR_BGR2RGB))
                idx_valid.append(i)
        if not batch:
            return out
        try:
            boxes_b, _, lms_b = self.aligner.detect(np.stack(batch), landmarks=True)
        except Exception:
            return out
        for j, i in enumerate(idx_valid):
            try:
                boxes, lms = boxes_b[j], lms_b[j]
                if boxes is None or lms is None or len(boxes) == 0:
                    continue
                k = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
                le, re_ = lms[k][0], lms[k][1]
                angle = math.degrees(math.atan2(re_[1] - le[1], re_[0] - le[0]))
                if abs(angle) < ALIGN_MIN_ROLL_DEG or abs(angle) > ALIGN_MAX_ROLL_DEG:
                    continue
                c = crops[i]
                sc = c.shape[0] / float(size)
                center = ((le[0] + re_[0]) / 2.0 * sc, (le[1] + re_[1]) / 2.0 * sc)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                out[i] = cv2.warpAffine(c, M, (c.shape[1], c.shape[0]), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REFLECT_101)
            except Exception:
                continue
        return out

    # --------------------------------------------------------------------------
    # PENCOCOKAN IDENTITAS (A + C)
    # --------------------------------------------------------------------------
    @staticmethod
    def thresholds_for(mask_status: str, base_threshold: float) -> Tuple[float, float]:
        """(batas_jarak, margin_ambigu) sesuai status masker."""
        if mask_status == "unmasked_face":
            return float(base_threshold), AMBIGUITY_MARGIN_UNMASKED
        return min(float(base_threshold) + MASKED_EXTRA_TOLERANCE, MASKED_MAX_THRESHOLD), AMBIGUITY_MARGIN_MASKED

    def _user_matrices(self, registered_users: List[Dict[str, Any]]):
        """Cache matriks template per anggota (dibangun ulang hanya jika daftar anggota berubah)."""
        key = (id(registered_users), len(registered_users),
               tuple((u.get("id"), len(u.get("embedding") or [])) for u in registered_users))
        if key == self._user_cache_key:
            return self._user_cache
        users, mats = [], []
        for u in registered_users:
            e = u.get("embedding")
            if not e:
                continue
            try:
                m = np.array(e if isinstance(e[0], list) else [e], dtype=np.float32)
            except Exception:
                continue
            if m.ndim != 2 or m.shape[0] == 0:
                continue
            users.append(u)
            mats.append(m)
        self._user_cache_key = key
        self._user_cache = (users, mats)
        return self._user_cache

    def distance_matrix(self, embeddings: List[Optional[List[float]]], registered_users: List[Dict[str, Any]]):
        """Matriks jarak [wajah x anggota] = jarak minimum ke semua template anggota tsb."""
        users, mats = self._user_matrices(registered_users)
        D = np.full((len(embeddings), len(users)), np.inf, dtype=np.float32)
        for i, q in enumerate(embeddings):
            if q is None:
                continue
            qv = np.asarray(q, dtype=np.float32)
            for j, m in enumerate(mats):
                if m.shape[1] == qv.shape[0]:
                    D[i, j] = float(np.min(np.linalg.norm(m - qv, axis=1)))
        return users, D

    @staticmethod
    def _solve_assignment(cost: np.ndarray, big: float) -> List[Tuple[int, int]]:
        """Hungarian (scipy) dengan fallback greedy. Mengembalikan pasangan (baris, kolom) yang valid (< big)."""
        if cost.size == 0:
            return []
        if linear_sum_assignment is not None:
            rows, cols = linear_sum_assignment(cost)
            pairs = list(zip(rows.tolist(), cols.tolist()))
        else:
            pairs, used_r, used_c = [], set(), set()
            for flat in np.argsort(cost, axis=None):
                r, c = divmod(int(flat), cost.shape[1])
                if r in used_r or c in used_c:
                    continue
                used_r.add(r); used_c.add(c); pairs.append((r, c))
        return [(r, c) for r, c in pairs if cost[r, c] < big]

    def assign_identities(self, D: np.ndarray, thresholds: List[float], margins: List[float]):
        """Pencocokan satu-ke-satu: satu anggota hanya boleh dipakai satu wajah dalam frame yang sama.
        Return list per wajah: (indeks_anggota | None, jarak_terbaik, ambigu: bool)."""
        n, m = D.shape
        results = [(None, float(np.min(D[i])) if m else 999.0, False) for i in range(n)]
        if n == 0 or m == 0:
            return results
        BIG = 1e6
        thr = np.asarray(thresholds, dtype=np.float32)[:, None]
        cost = np.where(np.isfinite(D) & (D <= thr), D, BIG).astype(np.float64)
        pairs = self._solve_assignment(cost, BIG)
        assigned_col = {c: r for r, c in pairs}
        for r, c in pairs:
            d1 = float(D[r, c])
            # Kandidat pembanding: anggota lain, kecuali yang jelas milik wajah lain (lebih dekat ke wajah itu)
            rivals = []
            for j in range(m):
                if j == c or not np.isfinite(D[r, j]):
                    continue
                owner = assigned_col.get(j)
                if owner is not None and owner != r and D[owner, j] < D[r, j]:
                    continue
                rivals.append(float(D[r, j]))
            ambiguous = bool(rivals) and (min(rivals) - d1) < margins[r]
            results[r] = (None if ambiguous else c, d1, ambiguous)
        return results

    def extract_embedding_from_crop(self, face_bgr: np.ndarray) -> Optional[List[float]]:
        """Mengekstrak vektor embedding ternormalisasi L2 (512 dimensi) menggunakan FP16 AMP inference."""
        if face_bgr is None or face_bgr.size == 0 or face_bgr.shape[0] < 20 or face_bgr.shape[1] < 20:
            return None
        
        try:
            face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(face_rgb, (160, 160), interpolation=cv2.INTER_LINEAR)
            tensor_img = torch.from_numpy(resized).to(self.device).permute(2, 0, 1).float().sub_(127.5).div_(128.0).unsqueeze(0)
            
            with torch.inference_mode(), torch.amp.autocast("cuda"):
                emb = self.facenet(tensor_img)
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                emb_list = emb.cpu().squeeze(0).numpy().tolist()
            return emb_list
        except Exception as e:
            print(f"[ERROR extract_embedding] {e}")
            return None

    def extract_batch_embeddings(self, face_crops: List[np.ndarray]) -> List[Optional[List[float]]]:
        """Ekstraksi biometrik dalam 1 batch tensor CUDA (Kecepatan 2x lipat saat banyak wajah)."""
        if not face_crops:
            return []
            
        valid_indices = []
        tensors = []
        for idx, crop in enumerate(face_crops):
            if crop is not None and crop.size > 0 and crop.shape[0] >= 20 and crop.shape[1] >= 20:
                face_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(face_rgb, (160, 160), interpolation=cv2.INTER_LINEAR)
                t = torch.from_numpy(resized).to(self.device).permute(2, 0, 1).float().sub_(127.5).div_(128.0)
                tensors.append(t)
                valid_indices.append(idx)
                
        results: List[Optional[List[float]]] = [None] * len(face_crops)
        if not tensors:
            return results
            
        try:
            batch_tensor = torch.stack(tensors)
            with torch.inference_mode(), torch.amp.autocast("cuda"):
                embs = self.facenet(batch_tensor)
                embs = torch.nn.functional.normalize(embs, p=2, dim=1)
                emb_arrays = embs.cpu().numpy()
                
            for out_idx, orig_idx in enumerate(valid_indices):
                results[orig_idx] = emb_arrays[out_idx].tolist()
        except Exception as e:
            print(f"[ERROR extract_batch_embeddings] {e}")
            # Fallback ke sequential jika batch error
            for idx in valid_indices:
                results[idx] = self.extract_embedding_from_crop(face_crops[idx])
                
        return results

    def register_face_from_image(self, img_input: Any) -> Tuple[bool, Optional[List[float]], Optional[np.ndarray], str]:
        """Mendeteksi wajah pada foto pendaftaran dan mengekstrak multi-template gallery kaya fitur:
        (Original + Mirror Flip + Lighting Shift + 3 Multi-Color Synthetic Masks + Periocular Crop).
        """
        try:
            if isinstance(img_input, (str, Path)):
                img = cv2.imread(str(img_input))
            elif isinstance(img_input, bytes):
                nparr = np.frombuffer(img_input, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            elif isinstance(img_input, np.ndarray):
                img = img_input
            else:
                return False, None, None, "Format gambar tidak didukung."
                
            if img is None:
                return False, None, None, "Gagal mengurai citra wajah."
            
            device_arg = 0 if torch.cuda.is_available() else "cpu"
            results = self.yolo_model.predict(img, conf=0.25, imgsz=640, device=device_arg, verbose=False)
            boxes = results[0].boxes
            
            h, w = img.shape[:2]
            cls_id = None
            if len(boxes) == 0:
                face_crop = self.crop_face_square(img, (0, 0, w, h), margin=0.0)
            else:
                best_box = max(boxes, key=lambda b: (b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1]))
                cls_id = int(best_box.cls[0])
                bbox = tuple(map(int, best_box.xyxy[0].tolist()))
                face_crop = self.crop_face_square(img, bbox, margin=0.15)
            
            # Face alignment (E): luruskan kemiringan kepala agar template konsisten
            face_crop = self.align_crops([face_crop])[0]
                
            base_embedding = self.extract_embedding_from_crop(face_crop)
            if base_embedding is None:
                return False, None, None, "Kualitas wajah terlalu rendah atau kabur untuk diekstrak."
                
            templates = [base_embedding]
            crops_to_batch = []
            
            # 1. Horizontal Flip (Simulasi cermin webcam)
            flip_crop = cv2.flip(face_crop, 1)
            crops_to_batch.append(flip_crop)
            
            # 2. Lighting Normalization Shift (Pencahayaan seimbang)
            bright_crop = cv2.convertScaleAbs(face_crop, alpha=1.08, beta=8)
            crops_to_batch.append(bright_crop)
            
            # 3. Augmentasi Masker Sintetis & Periocular jika didaftarkan tanpa masker
            if cls_id == 1 or cls_id is None:
                ch, cw = face_crop.shape[:2]
                pts = np.array([
                    [int(cw * 0.10), int(ch * 0.48)],
                    [int(cw * 0.50), int(ch * 0.40)],
                    [int(cw * 0.90), int(ch * 0.48)],
                    [int(cw * 0.85), int(ch * 0.98)],
                    [int(cw * 0.15), int(ch * 0.98)]
                ], np.int32)
                
                # Masker medis putih / terang
                sim_light = face_crop.copy()
                cv2.fillPoly(sim_light, [pts], (230, 230, 230))
                crops_to_batch.append(sim_light)
                
                # Masker kain gelap / hitam
                sim_dark = face_crop.copy()
                cv2.fillPoly(sim_dark, [pts], (45, 45, 45))
                crops_to_batch.append(sim_dark)
                
                # Masker bedah biru muda
                sim_blue = face_crop.copy()
                cv2.fillPoly(sim_blue, [pts], (210, 160, 70))
                crops_to_batch.append(sim_blue)
                
                # Potongan Periocular (Area mata & dahi untuk pencocokan masker presisi)
                peri_crop = face_crop[0:int(ch * 0.55), :]
                crops_to_batch.append(peri_crop)
                
                aug_embeddings = self.extract_batch_embeddings(crops_to_batch)
                for emb_item in aug_embeddings:
                    if emb_item is not None:
                        templates.append(emb_item)
                        
                msg = f"Berhasil mengekstrak {len(templates)} template biometrik presisi tinggi (sudut, pencahayaan, dan variasi masker)."
            else:
                aug_embeddings = self.extract_batch_embeddings(crops_to_batch)
                for emb_item in aug_embeddings:
                    if emb_item is not None:
                        templates.append(emb_item)
                msg = f"Berhasil mengekstrak {len(templates)} template biometrik wajah bermasker."
                
            return True, templates, face_crop, msg
        except Exception as e:
            return False, None, None, f"Terjadi kesalahan saat registrasi: {str(e)}"

    def match_face(self, query_embedding: List[float], registered_users: List[Dict[str, Any]], 
                   mask_status: str = "unmasked_face",
                   distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD) -> Tuple[Optional[Dict[str, Any]], float]:
        """Pencocokan satu wajah (dipakai untuk cek duplikat registrasi). Memakai batas & margin ambigu yang sama
        dengan pipeline live."""
        if not registered_users or query_embedding is None:
            return None, 999.0
        users, D = self.distance_matrix([query_embedding], registered_users)
        if D.shape[1] == 0:
            return None, 999.0
        thr, margin = self.thresholds_for(mask_status, distance_threshold)
        order = np.argsort(D[0])
        d1 = float(D[0, order[0]])
        if d1 > thr:
            return None, d1
        if len(order) > 1 and (float(D[0, order[1]]) - d1) < margin:
            return None, d1
        return users[int(order[0])], d1

    def enroll_face_id_multishot(self, images: List[Any]) -> Tuple[bool, Optional[List[float]], Optional[np.ndarray], str]:
        """Pendaftaran Wajah Multi-Shot ala Face ID Smartphone."""
        if not images:
            return False, None, None, "Tidak ada data gambar yang diterima."
            
        embeddings = []
        best_crop = None
        
        for idx, img_input in enumerate(images):
            try:
                success, emb, crop, msg = self.register_face_from_image(img_input)
                if success and emb is not None:
                    if isinstance(emb, list) and len(emb) > 0 and isinstance(emb[0], list):
                        embeddings.extend(emb)
                    else:
                        embeddings.append(emb)
                    if best_crop is None or idx == 0:
                        best_crop = crop
            except Exception as e:
                print(f"[FaceEngine] Error ekstraksi frame Face ID {idx}: {e}")
                
        if not embeddings:
            return False, None, None, "Wajah tidak terdeteksi jelas pada semua frame yang dikirim."
            
        return True, embeddings, best_crop, f"Sukses mengekstrak {len(embeddings)} template biometrik Face ID."

    # --------------------------------------------------------------------------
    # QUALITY GATE REGISTRASI (dipakai untuk kamera live & upload foto)
    # --------------------------------------------------------------------------
    @staticmethod
    def decode_image(img_input: Any) -> Optional[np.ndarray]:
        """Ubah bytes / path / ndarray menjadi citra BGR."""
        try:
            if isinstance(img_input, np.ndarray):
                return img_input
            if isinstance(img_input, (str, Path)):
                return cv2.imread(str(img_input))
            if isinstance(img_input, (bytes, bytearray)):
                return cv2.imdecode(np.frombuffer(img_input, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return None
        return None

    def assess_enrollment_image(self, img_input: Any, conf: float = 0.35) -> Dict[str, Any]:
        """Menilai kelayakan sebuah foto untuk registrasi biometrik.

        Penolakan (ok=False): tidak ada wajah, lebih dari satu wajah, wajah terlalu kecil/jauh.
        Peringatan (ok=True): memakai masker, terlalu gelap/terang, kurang tajam.
        """
        res: Dict[str, Any] = {
            "ok": False, "reason": "", "warnings": [], "bbox": None, "cls_id": None,
            "brightness": None, "sharpness": None, "score": 0, "face_ratio": 0.0,
        }
        img = self.decode_image(img_input)
        if img is None or img.size == 0:
            res["reason"] = "Gambar tidak bisa dibaca."
            return res

        h, w = img.shape[:2]
        try:
            device_arg = 0 if torch.cuda.is_available() else "cpu"
            results = self.yolo_model.predict(img, conf=conf, imgsz=640, iou=0.45, device=device_arg, verbose=False)
            boxes = results[0].boxes
        except Exception as e:
            res["reason"] = f"Gagal menjalankan deteksi wajah: {e}"
            return res

        faces = []
        for b in boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 < 10 or y2 - y1 < 10:
                continue
            faces.append(((x1, y1, x2, y2), int(b.cls[0]), float(b.conf[0])))

        if not faces:
            res["reason"] = "Wajah belum terdeteksi. Hadapkan wajah ke kamera dengan cahaya cukup."
            return res

        faces.sort(key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]), reverse=True)
        main_bbox, cls_id, _ = faces[0]
        main_area = (main_bbox[2] - main_bbox[0]) * (main_bbox[3] - main_bbox[1])
        others = [f for f in faces[1:] if (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]) >= 0.25 * main_area]
        res["bbox"] = main_bbox
        res["cls_id"] = cls_id

        if others:
            res["reason"] = f"Terdeteksi {len(others) + 1} wajah. Pastikan hanya satu orang di dalam frame."
            return res

        face_w = main_bbox[2] - main_bbox[0]
        res["face_ratio"] = face_w / float(w)
        if face_w < 80 or res["face_ratio"] < 0.14:
            res["reason"] = "Wajah terlalu jauh / kecil. Dekatkan wajah ke kamera."
            return res

        crop = self.crop_face_square(img, main_bbox, margin=0.15)
        gray = cv2.cvtColor(cv2.resize(crop, (160, 160)), cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        res["brightness"] = brightness
        res["sharpness"] = sharpness

        score = 100
        if cls_id != 1:
            res["warnings"].append("Wajah memakai masker. Foto pertama sebaiknya tanpa masker.")
            score -= 15
        if brightness < 60:
            res["warnings"].append("Pencahayaan terlalu gelap.")
            score -= 20
        elif brightness > 205:
            res["warnings"].append("Pencahayaan terlalu terang / silau.")
            score -= 15
        if sharpness < 40:
            res["warnings"].append("Gambar kurang tajam (blur). Usahakan tidak bergerak.")
            score -= 20
        if res["face_ratio"] < 0.20:
            score -= 5

        res["score"] = max(0, min(100, score))
        res["ok"] = True
        res["reason"] = "Wajah siap diambil." if not res["warnings"] else res["warnings"][0]
        return res

    def draw_enrollment_overlay(self, frame_bgr: np.ndarray, assessment: Dict[str, Any], hint: str = "") -> np.ndarray:
        """Overlay panduan registrasi: kotak wajah berwarna (hijau/kuning/merah) + bar status di bawah."""
        out = frame_bgr.copy()
        h, w = out.shape[:2]
        ok = assessment.get("ok")
        warns = assessment.get("warnings") or []
        if ok and not warns:
            color = (80, 200, 50)       # hijau
        elif ok:
            color = (20, 170, 245)      # kuning/oranye
        else:
            color = (60, 60, 235)       # merah

        bbox = assessment.get("bbox")
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
            self._draw_corner_brackets(out, x1, y1, x2, y2, color, length=24, thickness=3)

        # Bar status semi-transparan
        bar_h = 54 if hint else 38
        overlay = out.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (23, 15, 15), -1)
        out = cv2.addWeighted(overlay, 0.65, out, 0.35, 0)
        cv2.circle(out, (18, h - bar_h + 19), 6, color, -1, cv2.LINE_AA)
        msg = assessment.get("reason") or ""
        msg = msg.encode("ascii", "ignore").decode()  # OpenCV tidak mendukung karakter non-ASCII
        cv2.putText(out, msg[:70], (32, h - bar_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        if hint:
            hint_txt = hint.encode("ascii", "ignore").decode()
            cv2.putText(out, hint_txt[:80], (32, h - bar_h + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 200, 215), 1, cv2.LINE_AA)
        return out

    @staticmethod
    def _ascii(text: str) -> str:
        """OpenCV putText hanya mendukung ASCII."""
        return str(text).encode("ascii", "ignore").decode().strip() or "?"

    @staticmethod
    def _fill_rounded_rect(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color, radius: int = 6):
        radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
        if radius == 0:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            return
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for cx, cy in ((x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                       (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)):
            cv2.circle(img, (cx, cy), radius, color, -1, cv2.LINE_AA)

    def _draw_label_chip(self, img: np.ndarray, bbox, name: str, status: str, color):
        """Chip label 2 baris: nama (putih) + status berwarna, dengan aksen warna di kiri."""
        h_img, w_img = img.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        scale = max(0.34, min(0.9, w_img / 1100.0, bw / 150.0))
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs_name, fs_stat = 0.62 * scale / 0.58, 0.50 * scale / 0.58
        name_txt = "Tamu" if name.startswith("Tamu") else self._ascii(name)
        if len(name_txt) > 24:
            name_txt = name_txt[:22] + ".."
        stat_txt = self._ascii(status)
        (wn, hn), _ = cv2.getTextSize(name_txt, font, fs_name, 2)
        (ws, hs), _ = cv2.getTextSize(stat_txt, font, fs_stat, 1)
        pad = int(8 * scale / 0.58)
        stripe = max(3, int(4 * scale / 0.58))
        cw = max(wn, ws) + pad * 2 + stripe
        ch = hn + hs + pad * 2 + int(6 * scale / 0.58)

        cx1 = int(min(max(0, x1), max(0, w_img - cw)))
        cy1 = y1 - ch - 6
        if cy1 < 0:                       # tidak muat di atas -> taruh di bawah kotak
            cy1 = min(h_img - ch, y2 + 6)
        cy1 = int(max(0, cy1))
        cx2, cy2 = cx1 + cw, cy1 + ch

        overlay = img.copy()
        self._fill_rounded_rect(overlay, cx1, cy1, cx2, cy2, (28, 22, 17), radius=int(7 * scale / 0.58))
        cv2.addWeighted(overlay, 0.82, img, 0.18, 0, img)
        self._fill_rounded_rect(img, cx1, cy1, cx1 + stripe, cy2, color, radius=2)
        tx = cx1 + stripe + pad
        cv2.putText(img, name_txt, (tx, cy1 + pad + hn), font, fs_name, (255, 255, 255), 2 if scale > 0.6 else 1, cv2.LINE_AA)
        cv2.putText(img, stat_txt, (tx, cy2 - pad), font, fs_stat, color, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_corner_brackets(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: Tuple[int, int, int], length: int = 15, thickness: int = 2):
        """Menggambar aksen sudut modern (bracket corners) bergaya HUD Cyberpunk/AI Vision."""
        length = min(length, (x2 - x1) // 3, (y2 - y1) // 3)
        cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness + 1)
        cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness + 1)
        cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness + 1)
        cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness + 1)
        cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness + 1)
        cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness + 1)
        cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness + 1)
        cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness + 1)

    def _new_track(self, bbox, emb):
        trk = {
            "id": self._next_track_id,
            "bbox": bbox,
            "emb": None if emb is None else np.asarray(emb, dtype=np.float32),
            "history_id": deque(maxlen=ID_HISTORY_LEN),     # (user_id | None, jarak, ambigu)
            "history_mask": deque(maxlen=7),
            "locked_uid": None,
            "missed": 0,
        }
        self._next_track_id += 1
        self.tracks.append(trk)
        return trk

    def _associate_tracks(self, dets: List[Tuple[Tuple[int, int, int, int], Optional[List[float]]]]):
        """(B) Pasangkan semua deteksi ke track sekaligus (Hungarian) dengan biaya posisi + kemiripan wajah."""
        nD, nT = len(dets), len(self.tracks)
        assigned = [None] * nD
        if nD == 0 or nT == 0:
            return assigned
        BIG = 1e6
        cost = np.full((nD, nT), BIG, dtype=np.float64)
        for i, (bb, q) in enumerate(dets):
            bw = max(1, bb[2] - bb[0])
            cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
            for j, trk in enumerate(self.tracks):
                tb = trk["bbox"]
                iou = self._compute_iou(bb, tb)
                tcx, tcy = (tb[0] + tb[2]) / 2.0, (tb[1] + tb[3]) / 2.0
                cdist = math.hypot(cx - tcx, cy - tcy) / float(max(bw, tb[2] - tb[0], 1))
                if iou < 0.05 and cdist > 1.0:
                    continue                                  # terlalu jauh untuk track yang sama
                if q is not None and trk["emb"] is not None:
                    ed = float(np.linalg.norm(np.asarray(q, dtype=np.float32) - trk["emb"]))
                    if ed > TRACK_EMB_GATE:
                        continue                              # wajah berbeda orang -> jangan disatukan
                else:
                    ed = 0.6                                  # tanpa embedding: netral
                cost[i, j] = (1.0 - iou) + 0.5 * min(cdist, 2.0) + 0.9 * ed
        for i, j in self._solve_assignment(cost, BIG):
            assigned[i] = self.tracks[j]
        return assigned

    @staticmethod
    def _update_identity(trk: Dict[str, Any], fast_lock_uid=None):
        """(B) Voting multi-frame + kunci identitas (hysteresis) agar nama tidak lompat-lompat."""
        votes = Counter(uid for uid, _, _ in trk["history_id"] if uid is not None)
        locked = trk["locked_uid"]
        if locked is not None:
            others = [(u, c) for u, c in votes.most_common() if u != locked]
            if others and others[0][1] >= SWITCH_MIN_VOTES and votes.get(locked, 0) <= 2:
                trk["locked_uid"] = others[0][0]              # bukti kuat orang lain -> ganti
            elif len(trk["history_id"]) >= ID_HISTORY_LEN and votes.get(locked, 0) == 0:
                trk["locked_uid"] = None                      # tidak ada lagi bukti -> lepas kunci
        else:
            if fast_lock_uid is not None:
                trk["locked_uid"] = fast_lock_uid
            elif votes:
                top, cnt = votes.most_common(1)[0]
                if cnt >= LOCK_MIN_VOTES and cnt >= 0.6 * sum(votes.values()):
                    trk["locked_uid"] = top

    def process_frame(self, frame_bgr: np.ndarray, registered_users: List[Dict[str, Any]], 
                      conf_threshold: float = 0.25,
                      distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Memproses 1 frame video:
        1. Deteksi masker YOLOv8n
        2. (D) Hanya wajah >= RECOG_MIN_FACE_PX yang dikenali; (E) luruskan kemiringan kepala
        3. Ekstraksi embedding FaceNet (batch)
        4. (A) Pencocokan satu-ke-satu per frame + margin ambigu (C)
        5. (B) Global tracker IoU+embedding, voting & identity lock, resolusi konflik nama
        """
        annotated_frame = frame_bgr.copy()
        events = []
        
        device_arg = 0 if torch.cuda.is_available() else "cpu"
        results = self.yolo_model.predict(
            frame_bgr, conf=conf_threshold, imgsz=640, iou=0.45, device=device_arg, verbose=False
        )
        boxes = results[0].boxes
        h_frame, w_frame = frame_bgr.shape[:2]
        
        # 1. Kumpulkan deteksi valid
        dets = []   # dict: bbox, conf, cls, crop, recog(bool)
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_frame, x2), min(h_frame, y2)
            if (x2 - x1) < 22 or (y2 - y1) < 22:
                continue
            bbox = (x1, y1, x2, y2)
            dets.append({
                "bbox": bbox, "conf": float(box.conf[0]), "cls": int(box.cls[0]),
                "crop": self.crop_face_square(frame_bgr, bbox, margin=0.15),
                "recog": (x2 - x1) >= RECOG_MIN_FACE_PX,
            })
            
        if not dets:
            for trk in self.tracks:
                trk["missed"] += 1
            self.tracks = [t for t in self.tracks if t["missed"] < 5]
            return annotated_frame, events
        
        # 2-3. Alignment + embedding hanya untuk wajah yang cukup besar
        recog_idx = [i for i, d in enumerate(dets) if d["recog"]]
        recog_crops = [dets[i]["crop"] for i in recog_idx]
        if self.align_live and recog_crops:
            recog_crops = self.align_crops(recog_crops)
        recog_embs = self.extract_batch_embeddings(recog_crops) if recog_crops else []
        embeddings: List[Optional[List[float]]] = [None] * len(dets)
        for k, i in enumerate(recog_idx):
            embeddings[i] = recog_embs[k]
        
        # 4. Pencocokan satu-ke-satu per frame
        users, D = self.distance_matrix(embeddings, registered_users)
        thr_list, margin_list = [], []
        for d in dets:
            status = CLASSES[d["cls"]] if d["cls"] < len(CLASSES) else "unknown"
            t, mg = self.thresholds_for(status, distance_threshold)
            thr_list.append(t); margin_list.append(mg)
        raw = self.assign_identities(D, thr_list, margin_list)
        
        # 5. Asosiasi track global
        assigned_tracks = self._associate_tracks([(d["bbox"], embeddings[i]) for i, d in enumerate(dets)])
        user_by_id = {u["id"]: u for u in users}
        frame_tracks = []
        for i, d in enumerate(dets):
            trk = assigned_tracks[i] or self._new_track(d["bbox"], embeddings[i])
            trk["bbox"] = d["bbox"]
            trk["missed"] = 0
            trk["history_mask"].append((d["cls"], d["conf"]))
            q = embeddings[i]
            fast_uid = None
            if q is not None:
                qv = np.asarray(q, dtype=np.float32)
                if trk["emb"] is None:
                    trk["emb"] = qv
                else:
                    ema = 0.7 * trk["emb"] + 0.3 * qv
                    trk["emb"] = ema / max(1e-6, float(np.linalg.norm(ema)))
                u_idx, dist, amb = raw[i]
                uid = users[u_idx]["id"] if u_idx is not None else None
                trk["history_id"].append((uid, dist, amb))
                if uid is not None and dist <= FAST_LOCK_RATIO * thr_list[i]:
                    fast_uid = uid
            self._update_identity(trk, fast_uid)
            frame_tracks.append((i, trk))
        
        # 5b. Resolusi konflik: satu anggota tidak boleh tampil di dua wajah sekaligus
        by_uid: Dict[Any, List[Dict[str, Any]]] = {}
        for _, trk in frame_tracks:
            if trk["locked_uid"] is not None:
                by_uid.setdefault(trk["locked_uid"], []).append(trk)
        for uid, trks in by_uid.items():
            if len(trks) < 2:
                continue
            def strength(t):
                ds = [dd for u, dd, _ in t["history_id"] if u == uid]
                return (len(ds), -float(np.mean(ds)) if ds else -999.0)
            trks.sort(key=strength, reverse=True)
            for loser in trks[1:]:
                loser["locked_uid"] = None
                loser["history_id"] = deque([h for h in loser["history_id"] if h[0] != uid], maxlen=ID_HISTORY_LEN)
        
        # 6. Susun event & gambar HUD
        for i, trk in frame_tracks:
            d = dets[i]
            mask_votes = Counter(c for c, _ in trk["history_mask"])
            smooth_cls_id = mask_votes.most_common(1)[0][0]
            smooth_mask_status = CLASSES[smooth_cls_id] if smooth_cls_id < len(CLASSES) else "unknown"
            meta = CLASS_METADATA.get(smooth_cls_id, {
                "label": "TIDAK DIKETAHUI", "compliance": "MELANGGAR",
                "color_bgr": (180, 180, 180), "badge_icon": "UNKNOWN"
            })
            label_text, compliance, box_color = meta["label"], meta["compliance"], meta["color_bgr"]
            
            locked = trk["locked_uid"]
            matched_user = user_by_id.get(locked) if locked is not None else None
            hist = trk["history_id"]
            if matched_user is not None:
                ds = [dd for u, dd, _ in hist if u == locked]
                match_dist = float(np.mean(ds)) if ds else float(raw[i][1])
                person_name, person_id, user_id = matched_user["name"], matched_user["identifier"], matched_user["id"]
            else:
                match_dist = float(raw[i][1])
                n_unknown = sum(1 for u, _, amb in hist if u is None and not amb)
                n_votes = sum(1 for u, _, _ in hist if u is not None)
                if not d["recog"] and not hist:
                    person_name = STATUS_TOO_FAR
                elif n_unknown >= 4 and n_votes == 0:
                    person_name = STATUS_GUEST
                elif not d["recog"] and n_votes == 0:
                    person_name = STATUS_TOO_FAR
                else:
                    person_name = STATUS_VERIFYING
                person_id, user_id = "Unknown", None
                
            events.append({
                "user_id": user_id,
                "name": person_name,
                "identifier": person_id,
                "mask_status": smooth_mask_status,
                "mask_label": label_text,
                "compliance": compliance,
                "confidence": d["conf"],
                "match_dist": match_dist,
                "crop": d["crop"].copy(),
                "bbox": d["bbox"],
                "track_id": trk["id"],
            })
            
            x1, y1, x2, y2 = d["bbox"]
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)
            self._draw_corner_brackets(annotated_frame, x1, y1, x2, y2, box_color, length=22, thickness=2)
            self._draw_label_chip(annotated_frame, d["bbox"], person_name,
                                  f"{label_text}  {int(d['conf'] * 100)}%", box_color)
        
        # Prune track yang hilang
        seen = {trk["id"] for _, trk in frame_tracks}
        for trk in self.tracks:
            if trk["id"] not in seen:
                trk["missed"] += 1
        self.tracks = [t for t in self.tracks if t["missed"] < 5]
        
        return annotated_frame, events
