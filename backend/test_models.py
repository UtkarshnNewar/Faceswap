import cv2
import numpy as np
import onnxruntime
import os

os.chdir(os.path.dirname(__file__))

# Create a test image
img = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.ellipse(img, (320, 240), (100, 130), 0, 0, 360, (200, 180, 160), -1)
cv2.circle(img, (280, 200), 15, (50, 50, 50), -1)
cv2.circle(img, (360, 200), 15, (50, 50, 50), -1)
cv2.ellipse(img, (320, 280), (40, 20), 0, 0, 180, (80, 80, 80), 3)

# Save test image
cv2.imwrite('test_source.jpg', img)

# Load detection model
det = onnxruntime.InferenceSession('models/det_10g.onnx')
print('=== Detection Model ===')
print(f'Input: {det.get_inputs()[0].name} {det.get_inputs()[0].shape}')
for i, o in enumerate(det.get_outputs()):
    print(f'Output {i}: name={o.name}, shape={o.shape}')

# Preprocess for detection
h, w = img.shape[:2]
target_size = 640
scale = target_size / max(h, w)
new_h, new_w = int(h * scale), int(w * scale)
resized = cv2.resize(img, (new_w, new_h))
canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
canvas[:new_h, :new_w] = resized

blob = canvas.astype(np.float32) / 255.0
blob = blob.transpose(2, 0, 1)
blob = np.expand_dims(blob, axis=0)

outputs = det.run(None, {'input.1': blob})

# Show actual output data info
print('\n=== Output Analysis ===')
for i, o in enumerate(outputs):
    print(f'Output {i}: shape={o.shape}, dtype={o.dtype}, min={o.min():.4f}, max={o.max():.4f}')

# Try to parse as multi-scale face detector
# det_10g uses SCRFD architecture with 3 FPN levels
# Outputs 0,1,2 are scores for each scale
# Outputs 3,4,5 are bboxes for each scale
# Outputs 6,7,8 are landmarks for each scale

all_scores = []
all_bboxes = []
all_landmarks = []

for scale_idx in range(3):
    scores = outputs[scale_idx]      # [N, 1]
    bboxes = outputs[3 + scale_idx]  # [N, 4]
    lands = outputs[6 + scale_idx]   # [N, 10]
    all_scores.append(scores)
    all_bboxes.append(bboxes)
    all_landmarks.append(lands)
    
    # Threshold
    keep = scores[:, 0] > 0.3
    print(f'\nScale {scale_idx}: {np.sum(keep)} faces > 0.3 threshold (total {len(scores)})')
    if np.sum(keep) > 0:
        idx = np.argmax(scores[:, 0])
        print(f'  Best score: {scores[idx, 0]:.4f}')
        print(f'  Best bbox: {bboxes[idx]}')
        print(f'  Best lands: {lands[idx]}')

# Load recognition model
rec = onnxruntime.InferenceSession('models/w600k_r50.onnx')
print('\n=== Recognition Model ===')
print(f'Input: {rec.get_inputs()[0].name} {rec.get_inputs()[0].shape}')
print(f'Output: {rec.get_outputs()[0].name} {rec.get_outputs()[0].shape}')

face = np.random.randn(1, 3, 112, 112).astype(np.float32)
embedding = rec.run(None, {rec.get_inputs()[0].name: face})[0]
print(f'Embedding shape: {embedding.shape}')

# Load swap model
swap = onnxruntime.InferenceSession('inswapper_128.onnx')
print('\n=== Swap Model ===')
print(f'Inputs: {swap.get_inputs()[0].name} {swap.get_inputs()[0].shape}')
print(f'        {swap.get_inputs()[1].name} {swap.get_inputs()[1].shape}')
print(f'Output: {swap.get_outputs()[0].name} {swap.get_outputs()[0].shape}')

target = np.random.randn(1, 3, 128, 128).astype(np.float32)
source = np.random.randn(1, 512).astype(np.float32)
output = swap.run(None, {'target': target, 'source': source})[0]
print(f'Swap output shape: {output.shape}')
print('\nAll models loaded and tested successfully!')