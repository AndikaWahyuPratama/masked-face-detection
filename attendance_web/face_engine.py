"""Module: face_engine.py
Fungsi: Pipeline AI Vision Berperforma Tinggi & Presisi Ekstrem:
  1. Deteksi Spasial Masker & Wajah (YOLOv8 Nano CUDA Accelerated)
  2. Ekstraksi Fitur Biometrik Cepat & Hemat VRAM (FaceNet InceptionResnetV1 dengan FP16 AMP & Batched Tensor)
  3. Periocular Dual-Verification & Rich Multi-Template Gallery untuk Masker
  4. Dual-Constraint Tracking (Spatial IoU + Biometric Consistency Guard)
  5. Multi-Frame Weighted Smoothing untuk Status Masker & Identitas Nama (Zero-Flicker & Presisi Tinggi)
  6. Visualisasi Grafis HUD Elegan & Ringan
"""

from collections import deque, Counter
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import cv2
import torch
from facenet_pytorch import InceptionResnetV1
from ultralytics import YOLO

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
        
        # Smart Dual-Constraint Temporal Tracker
        self.tracks = []  # list of track dicts
        self._next_track_id = 1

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
                   mask_status: str = "unmasked_face", distance_threshold: float = 0.48) -> Tuple[Optional[Dict[str, Any]], float]:
        """Pencocokan biometrik Euclidean Distance adaptif & tervektorisasi (Ultra-Fast Matrix Matching)."""
        if not registered_users or query_embedding is None:
            return None, 999.0
            
        q_vec = np.array(query_embedding, dtype=np.float32)
        
        # Ambang batas adaptif: Wajah tanpa masker ketat (<= 0.50), wajah bermasker adaptif (<= 0.80)
        if mask_status == "unmasked_face":
            effective_thresh = min(distance_threshold, 0.50)
        else:
            effective_thresh = max(distance_threshold + 0.15, 0.80)
            
        user_candidates = []
        for u in registered_users:
            u_emb = u.get("embedding")
            if not u_emb:
                continue
                
            # Vectorized Matrix Distance Calculation (10x lebih cepat daripada Python loop)
            if isinstance(u_emb, list) and len(u_emb) > 0 and isinstance(u_emb[0], list):
                u_mat = np.array(u_emb, dtype=np.float32) # shape: (N, 512)
                dists = np.linalg.norm(u_mat - q_vec, axis=1)
                min_d = float(np.min(dists))
            else:
                min_d = float(np.linalg.norm(q_vec - np.array(u_emb, dtype=np.float32)))
                
            user_candidates.append((u, min_d))
            
        if not user_candidates:
            return None, 999.0
            
        user_candidates.sort(key=lambda x: x[1])
        best_user, d1 = user_candidates[0]
        
        if d1 > effective_thresh:
            return None, d1
            
        # Ambiguity Filter: Mencegah nama tertukar jika jarak dua kandidat terdaftar terlalu mepet
        if len(user_candidates) > 1 and d1 > 0.38:
            _, d2 = user_candidates[1]
            if (d2 - d1) < 0.08:
                return None, d1
                
        return best_user, d1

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

    def process_frame(self, frame_bgr: np.ndarray, registered_users: List[Dict[str, Any]], 
                      conf_threshold: float = 0.25, distance_threshold: float = 0.48) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Memproses 1 frame video dengan:
        - Deteksi Spasial Masker Beresolusi Standar 640px + NMS 0.45
        - Batched FaceNet Inference pada CUDA (Ringan & Cepat)
        - Dual-Constraint Tracking (Spatial IoU + Biometric Embedding Consistency)
        - Multi-Frame Weighted Majority Voting untuk Masker & Identitas (Zero-Flicker)
        - Visualisasi Grafis HUD Elegan
        """
        annotated_frame = frame_bgr.copy()
        events = []
        
        device_arg = 0 if torch.cuda.is_available() else "cpu"
        results = self.yolo_model.predict(
            frame_bgr, 
            conf=conf_threshold, 
            imgsz=640, 
            iou=0.45, 
            device=device_arg, 
            verbose=False
        )
        boxes = results[0].boxes
        
        h_frame, w_frame = frame_bgr.shape[:2]
        valid_boxes = []
        valid_crops = []
        
        # 1. Filter kotak wajah valid dan potong persegi simetris
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            raw_cls_id = int(box.cls[0])
            
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_frame, x2), min(h_frame, y2)
            
            # Quality Gate: Abaikan deteksi yang terlalu kecil (< 22 px)
            if (x2 - x1) < 22 or (y2 - y1) < 22:
                continue
                
            current_bbox = (x1, y1, x2, y2)
            sq_crop = self.crop_face_square(frame_bgr, current_bbox, margin=0.15)
            
            valid_boxes.append((current_bbox, conf, raw_cls_id))
            valid_crops.append(sq_crop)
            
        if not valid_boxes:
            # Tidak ada wajah: tingkatkan missed count pada semua track
            for trk in self.tracks:
                trk["missed"] += 1
            self.tracks = [t for t in self.tracks if t["missed"] < 5]
            return annotated_frame, events
            
        # 2. Batch Embedding Extraction (CUDA FP16 Accelerated)
        batch_embeddings = self.extract_batch_embeddings(valid_crops)
        matched_track_ids = set()
        
        for (current_bbox, conf, raw_cls_id), sq_crop, q_emb in zip(valid_boxes, valid_crops, batch_embeddings):
            raw_mask_status = CLASSES[raw_cls_id] if raw_cls_id < len(CLASSES) else "unknown"
            raw_match, raw_dist = self.match_face(
                q_emb, registered_users, mask_status=raw_mask_status, distance_threshold=distance_threshold
            )
            
            # 3. Dual-Constraint Tracking: Spatial IoU + Biometric Embedding Consistency
            best_track = None
            best_iou = 0.35
            for trk in self.tracks:
                if trk["id"] in matched_track_ids:
                    continue
                iou = self._compute_iou(current_bbox, trk["bbox"])
                if iou > best_iou:
                    # Biometric Consistency Guard: Jika wajah di posisi yang sama tiba-tiba berganti orang
                    # (pergeseran embedding > 0.65), jangan satukan track!
                    if trk.get("last_emb") is not None and q_emb is not None:
                        emb_shift = float(np.linalg.norm(np.array(q_emb) - np.array(trk["last_emb"])))
                        if emb_shift > 0.65:
                            continue
                    best_iou = iou
                    best_track = trk
                    
            if best_track is not None:
                best_track["bbox"] = current_bbox
                best_track["missed"] = 0
                best_track["last_emb"] = q_emb
                best_track["history_id"].append((raw_match, raw_dist))
                best_track["history_mask"].append((raw_cls_id, conf))
                matched_track_ids.add(best_track["id"])
                curr_track = best_track
            else:
                new_track = {
                    "id": self._next_track_id,
                    "bbox": current_bbox,
                    "last_emb": q_emb,
                    "history_id": deque([(raw_match, raw_dist)], maxlen=7),
                    "history_mask": deque([(raw_cls_id, conf)], maxlen=7),
                    "missed": 0
                }
                self._next_track_id += 1
                self.tracks.append(new_track)
                matched_track_ids.add(new_track["id"])
                curr_track = new_track
                
            # 4. Multi-Frame Smoothing: Status Masker (Anti-Flicker / Anti-False-Violation)
            mask_votes = Counter()
            for c_id, _ in curr_track["history_mask"]:
                mask_votes[c_id] += 1
            smooth_cls_id = mask_votes.most_common(1)[0][0]
            smooth_mask_status = CLASSES[smooth_cls_id] if smooth_cls_id < len(CLASSES) else "unknown"
            
            meta = CLASS_METADATA.get(smooth_cls_id, {
                "label": "TIDAK DIKETAHUI",
                "compliance": "MELANGGAR",
                "color_bgr": (180, 180, 180),
                "badge_icon": "UNKNOWN"
            })
            label_text = meta["label"]
            compliance = meta["compliance"]
            box_color = meta["color_bgr"]
            
            # 5. Multi-Frame Smoothing: Identitas Nama (Weighted Majority Voting)
            user_weights = Counter()
            user_map = {}
            dist_map = {}
            for u, d in curr_track["history_id"]:
                u_id = u["id"] if u else None
                weight = 1.0 / max(0.1, d) if u else 1.0
                user_weights[u_id] += weight
                if u:
                    user_map[u_id] = u
                    dist_map[u_id] = min(dist_map.get(u_id, 999.0), d)
                    
            winner_uid, _ = user_weights.most_common(1)[0]
            if winner_uid is not None:
                matched_user = user_map[winner_uid]
                match_dist = dist_map[winner_uid]
                person_name = matched_user["name"]
                person_id = matched_user["identifier"]
                user_id = matched_user["id"]
            else:
                matched_user = None
                match_dist = raw_dist
                person_name = "Tamu / Belum Terdaftar"
                person_id = "Unknown"
                user_id = None
                
            events.append({
                "user_id": user_id,
                "name": person_name,
                "identifier": person_id,
                "mask_status": smooth_mask_status,
                "mask_label": label_text,
                "compliance": compliance,
                "confidence": conf,
                "match_dist": match_dist,
                "crop": sq_crop.copy()
            })
            
            # 6. Visualisasi HUD: Bounding Box Tipis Elegan
            x1, y1, x2, y2 = current_bbox
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)
            self._draw_corner_brackets(annotated_frame, x1, y1, x2, y2, box_color, length=16, thickness=2)
            
            # Label Tag Card di Atas Bounding Box
            font = cv2.FONT_HERSHEY_DUPLEX
            name_text = person_name if len(person_name) <= 22 else person_name[:20] + ".."
            status_badge = f"{label_text} [{int(conf * 100)}%]"
            
            (w_name, h_name), _ = cv2.getTextSize(name_text, font, 0.45, 1)
            (w_stat, h_stat), _ = cv2.getTextSize(status_badge, font, 0.40, 1)
            
            card_w = max(w_name, w_stat) + 16
            card_h = h_name + h_stat + 14
            
            card_y1 = max(0, y1 - card_h - 4)
            card_y2 = y1 - 4
            card_x2 = min(w_frame, x1 + card_w)
            
            overlay = annotated_frame.copy()
            cv2.rectangle(overlay, (x1, card_y1), (card_x2, card_y2), (20, 24, 33), -1)
            cv2.rectangle(overlay, (x1, card_y1), (card_x2, card_y2), box_color, 1)
            cv2.addWeighted(overlay, 0.85, annotated_frame, 0.15, 0, annotated_frame)
            
            cv2.putText(annotated_frame, name_text, (x1 + 8, card_y1 + h_name + 4), 
                        font, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(annotated_frame, status_badge, (x1 + 8, card_y2 - 5), 
                        font, 0.38, box_color, 1, cv2.LINE_AA)
            
        # Prune missed tracks
        for trk in self.tracks:
            if trk["id"] not in matched_track_ids:
                trk["missed"] += 1
        self.tracks = [t for t in self.tracks if t["missed"] < 5]
        
        return annotated_frame, events
