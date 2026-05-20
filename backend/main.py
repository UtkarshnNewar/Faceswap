import os
import sys
import cv2
import numpy as np
import onnx
from onnx import numpy_helper

_NVIDIA_DLL_HANDLES = []

def add_nvidia_dll_directories():
    """Make CUDA/cuDNN DLLs from pip NVIDIA packages visible to ONNX Runtime."""
    site_packages = os.path.join(sys.prefix, "Lib", "site-packages")
    dll_dirs = [
        os.path.join(site_packages, "nvidia", "cublas", "bin"),
        os.path.join(site_packages, "nvidia", "cuda_runtime", "bin"),
        os.path.join(site_packages, "nvidia", "cuda_nvrtc", "bin"),
        os.path.join(site_packages, "nvidia", "cudnn", "bin"),
        os.path.join(site_packages, "nvidia", "cufft", "bin"),
        os.path.join(site_packages, "nvidia", "curand", "bin"),
        os.path.join(site_packages, "nvidia", "cusolver", "bin"),
        os.path.join(site_packages, "nvidia", "cusparse", "bin"),
        os.path.join(site_packages, "nvidia", "nvjitlink", "bin"),
    ]
    existing_dirs = [path for path in dll_dirs if os.path.isdir(path)]

    if existing_dirs:
        os.environ["PATH"] = os.pathsep.join(existing_dirs + [os.environ.get("PATH", "")])

    if hasattr(os, "add_dll_directory"):
        for path in existing_dirs:
            _NVIDIA_DLL_HANDLES.append(os.add_dll_directory(path))

add_nvidia_dll_directories()

import onnxruntime
from fastapi import FastAPI, File, Form, UploadFile, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse
import shutil
from tempfile import NamedTemporaryFile

from contextlib import asynccontextmanager

BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Global model sessions
det_session = None
rec_session = None
swap_session = None
gender_session = None
source_embedding_map = None

def load_models():
    global det_session, rec_session, swap_session, gender_session, source_embedding_map
    providers = ['CPUExecutionProvider']
    if 'CUDAExecutionProvider' in onnxruntime.get_available_providers():
        providers = [
            (
                'CUDAExecutionProvider',
                {
                    'device_id': 0,
                    'gpu_mem_limit': 5 * 1024 * 1024 * 1024,
                    'arena_extend_strategy': 'kSameAsRequested',
                },
            ),
            'CPUExecutionProvider',
        ]
    
    det_path = os.path.join(MODELS_DIR, "det_10g.onnx")
    rec_path = os.path.join(MODELS_DIR, "w600k_r50.onnx")
    swap_path = os.path.join(os.path.dirname(__file__), "inswapper_128.onnx")
    gender_path = os.path.join(MODELS_DIR, "genderage.onnx")
    
    det_session = onnxruntime.InferenceSession(det_path, providers=providers)
    rec_session = onnxruntime.InferenceSession(rec_path, providers=providers)
    swap_session = onnxruntime.InferenceSession(swap_path, providers=providers)
    swap_model = onnx.load(swap_path)
    for initializer in swap_model.graph.initializer:
        if initializer.name == "buff2fs":
            source_embedding_map = numpy_helper.to_array(initializer)
            break
    if os.path.exists(gender_path):
        gender_session = onnxruntime.InferenceSession(gender_path, providers=providers)

@asynccontextmanager
async def lifespan(app):
    load_models()
    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/status")
def app_status():
    def providers_for(session):
        return session.get_providers() if session is not None else []

    return {
        "available_providers": onnxruntime.get_available_providers(),
        "detector_providers": providers_for(det_session),
        "recognition_providers": providers_for(rec_session),
        "swap_providers": providers_for(swap_session),
        "using_gpu": any(
            providers and providers[0] == "CUDAExecutionProvider"
            for providers in [
                providers_for(det_session),
                providers_for(rec_session),
                providers_for(swap_session),
            ]
        ),
        "frame_dropping": False,
    }

# Serve static frontend (API routes must be registered BEFORE static mount)
from fastapi.responses import FileResponse

if os.path.exists(os.path.join(STATIC_DIR, "index.html")):
    @app.get("/")
    def serve_frontend():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

# Use OpenCV DNN face detection (more reliable than manual SCRFD parsing)
# Download the face detection prototxt and caffemodel
import urllib.request

def init_face_detector():
    """Initialize OpenCV DNN face detector"""
    proto_path = os.path.join(MODELS_DIR, "deploy.prototxt")
    model_path = os.path.join(MODELS_DIR, "res10_300x300_ssd_iter_140000.caffemodel")
    
    if not os.path.exists(model_path):
        print("Downloading face detection model (300KB)...")
        # Download prototxt
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
            proto_path
        )
        # Download caffemodel
        urllib.request.urlretrieve(
            "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
            model_path
        )
    
    net = cv2.dnn.readNetFromCaffe(proto_path, model_path)
    return net

face_detector = None

def detect_faces(img):
    """Detect faces using OpenCV DNN face detector"""
    global face_detector
    if face_detector is None:
        face_detector = init_face_detector()
    
    h, w = img.shape[:2]
    blob = cv2.dnn.blobFromImage(img, 1.0, (300, 300), [104, 117, 123])
    face_detector.setInput(blob)
    detections = face_detector.forward()
    
    results = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            # Clamp to image bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w-1, x2), min(h-1, y2)
            area = max(0, x2 - x1) * max(0, y2 - y1)
            results.append({
                'bbox': [x1, y1, x2, y2],
                'score': float(confidence),
                'area': area,
                'center_x': (x1 + x2) / 2,
                'center_y': (y1 + y2) / 2,
            })
    
    # Sort by score descending
    results.sort(key=lambda r: -r['score'])
    return results[:5]

def preprocess_face(img, bbox):
    """Crop and resize face to 112x112"""
    x1, y1, x2, y2 = bbox
    # Expand bbox slightly
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    size = max(bw, bh)
    size = int(size * 1.5)  # expand 50%
    x1 = max(0, cx - size // 2)
    y1 = max(0, cy - size // 2)
    x2 = min(w, cx + size // 2)
    y2 = min(h, cy + size // 2)
    
    face = img[y1:y2, x1:x2]
    if face.size == 0:
        return None
    
    face = cv2.resize(face, (112, 112))
    face = face.astype(np.float32)
    # Normalize - ArcFace uses different normalization
    face = (face - 127.5) / 127.5
    face = face.transpose(2, 0, 1)  # HWC -> CHW
    face = np.expand_dims(face, axis=0)
    return face

def get_face_embedding(face_blob):
    """Get 512-dim face embedding using ArcFace"""
    input_name = rec_session.get_inputs()[0].name
    embedding = rec_session.run(None, {input_name: face_blob})[0]
    # L2 normalize
    embedding = embedding / np.linalg.norm(embedding, axis=1, keepdims=True)
    return embedding

def preprocess_swap_target(img, bbox):
    """Crop and resize target face to 128x128 for inswapper"""
    x1, y1, x2, y2 = bbox
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    size = max(bw, bh)
    size = int(size * 1.5)
    x1 = max(0, cx - size // 2)
    y1 = max(0, cy - size // 2)
    x2 = min(w, cx + size // 2)
    y2 = min(h, cy + size // 2)
    
    face = img[y1:y2, x1:x2]
    if face.size == 0:
        return None
    
    face = cv2.resize(face, (128, 128))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = face.astype(np.float32) / 255.0
    face = face.transpose(2, 0, 1)  # HWC -> CHW
    face = np.expand_dims(face, axis=0)
    return face

def run_swap(source_embedding, target_face):
    """Run inswapper model"""
    input_target = swap_session.get_inputs()[0].name  # 'target'
    input_source = swap_session.get_inputs()[1].name  # 'source'
    output_name = swap_session.get_outputs()[0].name
    
    mapped_source = source_embedding
    if source_embedding_map is not None:
        mapped_source = np.dot(mapped_source, source_embedding_map)
        mapped_source = mapped_source / np.linalg.norm(mapped_source, axis=1, keepdims=True)
        mapped_source = mapped_source.astype(np.float32)

    result = swap_session.run(
        [output_name],
        {input_target: target_face, input_source: mapped_source}
    )[0]
    
    # Convert back to image
    result = result[0].transpose(1, 2, 0)  # CHW -> HWC
    result = np.clip(result * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

def preprocess_gender(img, bbox):
    """Crop and resize face to 96x96 for gender detection"""
    x1, y1, x2, y2 = bbox
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    size = max(bw, bh)
    size = int(size * 1.5)
    x1 = max(0, cx - size // 2)
    y1 = max(0, cy - size // 2)
    x2 = min(w, cx + size // 2)
    y2 = min(h, cy + size // 2)
    
    face = img[y1:y2, x1:x2]
    if face.size == 0:
        return None
    
    face = cv2.resize(face, (96, 96))
    face = face.astype(np.float32)
    face = face.transpose(2, 0, 1)  # HWC -> CHW
    face = np.expand_dims(face, axis=0)
    return face

def detect_gender(face_blob):
    """Detect gender using genderage model. Returns 'male' or 'female'"""
    if gender_session is None:
        return 'unknown'
    input_name = gender_session.get_inputs()[0].name
    output = gender_session.run(None, {input_name: face_blob})[0]
    # Output (1, 3): [gender, age1, age2] - gender > 0.5 = male
    gender_score = float(output[0, 0])
    return 'male' if gender_score > 0.5 else 'female'

def select_faces_by_prompt(img, faces, prompt):
    """Select target face(s) from detected faces using a simple user prompt."""
    if not faces:
        return []

    if len(faces) == 1:
        return [faces[0]]
    
    prompt_lower = prompt.lower().strip()
    if not prompt_lower:
        prompt_lower = "largest"

    if prompt_lower in ['all', 'everyone', 'every face', 'all faces']:
        return faces

    if prompt_lower in ['largest', 'biggest', 'main', 'front', 'closest']:
        return [max(faces, key=lambda face: face.get('area', 0))]

    if prompt_lower in ['smallest']:
        return [min(faces, key=lambda face: face.get('area', 0))]

    if prompt_lower in ['left', 'leftmost', 'first from left']:
        return [min(faces, key=lambda face: face.get('center_x', 0))]

    if prompt_lower in ['right', 'rightmost', 'first from right']:
        return [max(faces, key=lambda face: face.get('center_x', 0))]

    if prompt_lower in ['top', 'upper']:
        return [min(faces, key=lambda face: face.get('center_y', 0))]

    if prompt_lower in ['bottom', 'lower']:
        return [max(faces, key=lambda face: face.get('center_y', 0))]

    target_gender = None
    if prompt_lower in ['boy', 'male', 'man', 'guy']:
        target_gender = 'male'
    elif prompt_lower in ['girl', 'female', 'woman', 'lady']:
        target_gender = 'female'
    
    if target_gender is None:
        # Use prompt as index if numeric
        try:
            idx = min(max(int(prompt_lower) - 1, 0), len(faces) - 1)
            return [faces[idx]]
        except ValueError:
            return [max(faces, key=lambda face: face.get('area', 0))]
    
    # Detect gender for each face and find matching one
    for face in faces:
        face_blob = preprocess_gender(img, face['bbox'])
        if face_blob is not None:
            gender = detect_gender(face_blob)
            if gender == target_gender:
                return [face]
    
    # Fallback to the largest face if no match
    return [max(faces, key=lambda face: face.get('area', 0))]

def select_faces_by_anchor(faces, anchor_x_ratio, width):
    if not faces or width <= 0:
        return []

    anchor_x = anchor_x_ratio * width
    return [min(faces, key=lambda face: abs(face.get('center_x', 0) - anchor_x))]

def blend_face(original_img, swapped_face, bbox):
    """Blend the swapped face back into the original image"""
    x1, y1, x2, y2 = bbox
    h, w = original_img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    size = max(bw, bh)
    size = int(size * 1.5)
    
    src_x1 = max(0, cx - size // 2)
    src_y1 = max(0, cy - size // 2)
    src_x2 = min(w, cx + size // 2)
    src_y2 = min(h, cy + size // 2)
    
    # Resize swapped face to match the crop area
    sw = src_x2 - src_x1
    sh = src_y2 - src_y1
    if sw <= 0 or sh <= 0:
        return original_img
    
    swapped_resized = cv2.resize(swapped_face, (sw, sh))
    
    # Create a mask for blending
    mask = np.ones((sh, sw), dtype=np.float32) * 255
    # Feather the edges
    kernel_size = max(sw, sh) // 10
    if kernel_size > 1:
        mask = cv2.GaussianBlur(mask, (kernel_size | 1, kernel_size | 1), 0)
    mask = mask / 255.0
    mask_3ch = np.stack([mask, mask, mask], axis=2)
    
    result = original_img.copy()
    roi = result[src_y1:src_y2, src_x1:src_x2]
    
    blended = (swapped_resized * mask_3ch + roi * (1 - mask_3ch)).astype(np.uint8)
    result[src_y1:src_y2, src_x1:src_x2] = blended
    
    return result

def swap_selected_faces(img, faces, src_embedding):
    result = img
    for face in faces:
        tgt_face_blob = preprocess_swap_target(result, face['bbox'])
        if tgt_face_blob is None:
            continue

        swapped = run_swap(src_embedding, tgt_face_blob)
        result = blend_face(result, swapped, face['bbox'])
    return result

@app.post("/swap-image")
def swap_image(
    source_face: UploadFile = File(...),
    target_media: UploadFile = File(...),
    target_prompt: str = Form("largest"),
):
    src_path = None
    tgt_path = None
    try:
        # Save uploaded files
        with NamedTemporaryFile(delete=False, suffix='.jpg') as src_tmp, \
             NamedTemporaryFile(delete=False, suffix='.jpg') as tgt_tmp:
            shutil.copyfileobj(source_face.file, src_tmp)
            shutil.copyfileobj(target_media.file, tgt_tmp)
            src_path, tgt_path = src_tmp.name, tgt_tmp.name
        
        # Load images
        src_img = cv2.imread(src_path)
        tgt_img = cv2.imread(tgt_path)
        
        if src_img is None or tgt_img is None:
            raise Exception("Could not read image files")
        
        # Detect face in source
        src_faces = detect_faces(src_img)
        if len(src_faces) == 0:
            raise Exception("No face found in source image")
        src_face = src_faces[0]
        
        # Get face embedding from source
        src_face_blob = preprocess_face(src_img, src_face['bbox'])
        if src_face_blob is None:
            raise Exception("Failed to process source face")
        src_embedding = get_face_embedding(src_face_blob)
        
        # Detect face in target
        tgt_faces = detect_faces(tgt_img)
        if len(tgt_faces) == 0:
            raise Exception("No face found in target image")
        selected_faces = select_faces_by_prompt(tgt_img, tgt_faces, target_prompt)
        if len(selected_faces) == 0:
            raise Exception("Could not match the target face prompt")
        
        result = swap_selected_faces(tgt_img, selected_faces, src_embedding)
        
        # Cleanup
        os.remove(src_path)
        os.remove(tgt_path)
        
        # Return result
        _, img_encoded = cv2.imencode('.jpg', result)
        return Response(content=img_encoded.tobytes(), media_type="image/jpeg")
    
    except Exception as e:
        # Cleanup on error
        for p in [src_path, tgt_path]:
            try: os.remove(p)
            except: pass
        return Response(content=str(e), status_code=400)

@app.post("/swap-video")
def swap_video(
    source_face: UploadFile = File(...),
    target_media: UploadFile = File(...),
    target_prompt: str = Form("largest"),
):
    src_path = None
    tgt_path = None
    out_path = None
    try:
        # Save uploaded files
        with NamedTemporaryFile(delete=False, suffix='.jpg') as src_tmp, \
             NamedTemporaryFile(delete=False, suffix='.mp4') as tgt_tmp:
            shutil.copyfileobj(source_face.file, src_tmp)
            shutil.copyfileobj(target_media.file, tgt_tmp)
            src_path, tgt_path = src_tmp.name, tgt_tmp.name
        
        # Load source image and get face embedding
        src_img = cv2.imread(src_path)
        if src_img is None:
            raise Exception("Could not read source image")
        
        src_faces = detect_faces(src_img)
        if len(src_faces) == 0:
            raise Exception("No face found in source image")
        src_face = src_faces[0]
        
        src_face_blob = preprocess_face(src_img, src_face['bbox'])
        src_embedding = get_face_embedding(src_face_blob)
        
        # Process video
        cap = cv2.VideoCapture(tgt_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or width <= 0 or height <= 0:
            raise Exception("Could not read target video metadata")

        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_path = tgt_path + '_out.mp4'
        out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        if not out.isOpened():
            raise Exception("Could not create output video")
        
        frame_count = 0
        anchor_x_ratio = None
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect faces in frame
            faces = detect_faces(frame)
            if len(faces) > 0:
                if anchor_x_ratio is None:
                    selected_faces = select_faces_by_prompt(frame, faces, target_prompt)
                    if selected_faces and target_prompt.lower().strip() not in ['all', 'everyone', 'every face', 'all faces']:
                        anchor_x_ratio = selected_faces[0].get('center_x', 0) / width
                else:
                    selected_faces = select_faces_by_anchor(faces, anchor_x_ratio, width)
                frame = swap_selected_faces(frame, selected_faces, src_embedding)
            
            out.write(frame)
            frame_count += 1
        
        cap.release()
        out.release()
        
        # Cleanup source
        os.remove(src_path)
        os.remove(tgt_path)
        
        # Stream the video back
        def iterfile():
            with open(out_path, mode="rb") as f:
                yield from f
            os.remove(out_path)
        
        return StreamingResponse(iterfile(), media_type="video/mp4")
    
    except Exception as e:
        for p in [src_path, tgt_path]:
            try: os.remove(p)
            except: pass
        if out_path:
            try: os.remove(out_path)
            except: pass
        return Response(content=str(e), status_code=400)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
