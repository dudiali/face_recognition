import argparse, time, pickle, cv2, numpy as np
from collections import defaultdict, deque
from insightface.app import FaceAnalysis
import signal, sys

def load_bank(path):
    with open(path, "rb") as f:
        bank = pickle.load(f)
    labels = bank["labels"]
    vectors = bank["vectors"].astype(np.float32)  
    return labels, vectors

def cosine_sims(matrix, vec):
    return matrix @ vec

def draw_box(img, bbox, color=(0,255,0), thick=2, label=None):
    x1,y1,x2,y2 = map(int, bbox)
    cv2.rectangle(img, (x1,y1), (x2,y2), color, thick)
    if label:
        cv2.putText(img, label, (x1, max(0, y1-8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

def main(args):
    stop = False
    def _sigint(*_): 
        nonlocal stop; stop = True
    signal.signal(signal.SIGINT, _sigint)

    labels, vectors = load_bank(args.facebank)
    if len(labels) == 0:
        print("Facebank kosong. Jalankan build_facebank.py dulu."); return

    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=(-1 if args.cpu else 0), det_size=(640, 640))

    backend = cv2.CAP_AVFOUNDATION  
    cap = cv2.VideoCapture(args.cam_index, backend)
    if not cap.isOpened():
        raise RuntimeError("Gagal buka kamera. Cek izin System Settings → Privacy & Security → Camera.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    win = "Realtime Face Recognition"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    last_pos      = {}                 
    name_buffers  = {}                 
    last_seen     = {}                  
    next_tid      = 0
    DIST_THRESH   = float(args.track_dist)     
    FORGET_SEC    = float(args.track_forget)   

    last_announce = defaultdict(lambda: 0.0)  
    font = cv2.FONT_HERSHEY_SIMPLEX

    prev = time.time(); fps = 0.0
    try:
        while not stop:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            now = time.time()
            fps = 0.9*fps + 0.1*(1.0 / max(now - prev, 1e-6))
            prev = now

            faces = app.get(frame)

            assigned_tids = []
            centers = []
            for f in faces:
                x1,y1,x2,y2 = f.bbox
                cx, cy = (x1+x2)/2.0, (y1+y2)/2.0

                best_tid, best_dist = None, 1e9
                for tid, (px, py) in last_pos.items():
                    d = ((cx-px)**2 + (cy-py)**2) ** 0.5
                    if d < best_dist:
                        best_dist, best_tid = d, tid

                if best_tid is not None and best_dist <= DIST_THRESH:
                    tid = best_tid
                    last_pos[tid] = (cx, cy)
                else:
                    tid = next_tid; next_tid += 1
                    last_pos[tid] = (cx, cy)
                    name_buffers[tid] = deque(maxlen=args.smooth)

                last_seen[tid] = now
                assigned_tids.append((tid, f))
                centers.append((cx, cy))

            for (tid, f) in assigned_tids:
                emb = f.normed_embedding.astype(np.float32)
                sims = cosine_sims(vectors, emb)
                i = int(np.argmax(sims)); sim = float(sims[i])
                name = labels[i] if sim >= args.threshold else "Unknown"

                name_buffers[tid].append(name)
                vals, cnts = np.unique(np.array(name_buffers[tid], dtype=object), return_counts=True)
                smooth_name = str(vals[int(np.argmax(cnts))])

                if smooth_name != "Unknown" and (now - last_announce[smooth_name] > args.cooldown):
                    print(f"[EVENT] {smooth_name} sim={sim:.2f} t={int(now)}")
                    last_announce[smooth_name] = now

                color = (0,255,0) if smooth_name != "Unknown" else (0,0,255)
                draw_box(frame, f.bbox, color, 2, f"{smooth_name} {sim:.2f}")

            stale = [tid for tid, t in last_seen.items() if now - t > FORGET_SEC]
            for tid in stale:
                last_seen.pop(tid, None)
                last_pos.pop(tid, None)
                name_buffers.pop(tid, None)

            cv2.putText(frame, f"FPS: {fps:.1f}", (10,30), font, 0.8, (0,255,255), 2)
            cv2.imshow(win, frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord('q')): 
                break
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except:
            pass

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--facebank", default="facebank.pkl")
    ap.add_argument("--threshold", type=float, default=0.35, help="cosine threshold (0.3-0.5)")
    ap.add_argument("--cooldown", type=float, default=3.0, help="detik debounce event per identitas")
    ap.add_argument("--smooth", type=int, default=5, help="panjang buffer smoothing nama")
    ap.add_argument("--cpu", action="store_true", help="pakai CPU (ctx_id=-1)")
    ap.add_argument("--cam-index", type=int, default=0, help="index kamera (0=default)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--track-dist", type=float, default=80.0, help="ambang jarak piksel untuk link track")
    ap.add_argument("--track-forget", type=float, default=1.5, help="hapus track kalau tak terlihat (detik)")
    args = ap.parse_args()
    main(args)
