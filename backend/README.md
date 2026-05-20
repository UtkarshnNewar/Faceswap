# Face Swap Backend

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the server:
   ```bash
   python main.py
   ```
   The app will be available at **http://localhost:8000**

## API Endpoints

- **`GET /`** - Serves the Face Swap web UI
- **`GET /status`** - Shows whether ONNX Runtime is using GPU providers and confirms video frame dropping is off
- **`POST /swap-image`** - Swap face in an image
  - Parameters: `source_face` (image file), `target_media` (image file), `target_prompt` (optional text)
  - Returns: JPEG image with the swapped face
- **`POST /swap-video`** - Swap face in a video
  - Parameters: `source_face` (image file), `target_media` (video file), `target_prompt` (optional text)
  - Returns: MP4 video with faces swapped

`target_prompt` chooses which detected target face to replace. Supported values include `largest`, `left`, `right`, `top`, `bottom`, `1`, `2`, `all`, `male`, and `female`.

## How it works

1. **Face Detection**: Uses OpenCV DNN (SSD face detector from Caffe)
2. **Face Recognition**: Uses ONNX ArcFace (`w600k_r50.onnx`) to generate 512-dim face embeddings
3. **Face Swap**: Uses ONNX Inswapper (`inswapper_128.onnx`) model
4. **Blending**: Feathers edges for seamless compositing

Video output keeps the original frame count and FPS. This avoids choppy playback; GPU acceleration is used when `CUDAExecutionProvider` is available.

## Model Files

All model files are stored in the `models/` directory:
- `det_10g.onnx` - Face detection model (from buffalo_l.zip)
- `w600k_r50.onnx` - ArcFace recognition model (from buffalo_l.zip)  
- `res10_300x300_ssd_iter_140000.caffemodel` - OpenCV face detector (auto-downloaded)
- `inswapper_128.onnx` - Face swap model (downloaded separately)

No Node.js required - the frontend is a static HTML file served by FastAPI.
