build_weights.py
programmed.pt

I visually inspected all ten class sheets and constructed the weights offline. Two builds produced byte-identical checkpoints. Static verification with NumPy confirmed all eight original keys and shapes, finite float32 values, and exact equality after reload. PyTorch was unavailable for a native load check. No network or layer was executed.
