import os, glob, pickle, cv2, numpy as np
from insightface.app import FaceAnalysis

DATA_DIR = "faces"
OUT = "facebank.pkl"

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))  

labels, vectors = [], []
for person_dir in sorted(glob.glob(os.path.join(DATA_DIR, "*"))):
    label = os.path.basename(person_dir)
    embs = []
    for p in glob.glob(os.path.join(person_dir, "*.*")):
        img = cv2.imread(p); 
        if img is None: continue
        faces = app.get(img)
        if not faces: continue
        f = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
        embs.append(f.normed_embedding)  
    if embs:
        labels.append(label)
        vectors.append(np.mean(np.stack(embs,0),0))

with open(OUT, "wb") as f:
    pickle.dump({"labels": labels, "vectors": np.stack(vectors)}, f)
print("Saved:", OUT, "ids:", labels)
