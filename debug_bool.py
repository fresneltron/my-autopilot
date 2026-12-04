import numpy as np
s = np.array([0.0, 1.0], dtype=float)
try:
    print(~s)
except Exception as e:
    print(f"Error: {e}")
print(s.astype(bool))
print(~s.astype(bool))
