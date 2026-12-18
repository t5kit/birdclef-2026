"""CNN on log-mel distilled from Perch v2 (GPU training; CPU inference through ONNX).

- perch_targets: Perch v2 (TensorFlow, GPU) embeddings and target logits for every 5 s window
  of train_audio (up to `max_windows` per file) and of every train_soundscapes file.
- frontend / train: a timm CNN that learns those targets and the train_audio labels, exported
  to ONNX. Labeled soundscape labels are never used, so the usual CV stays clean.
"""
