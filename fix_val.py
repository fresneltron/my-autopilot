import pandas as pd
lines = open('src/validation.py').readlines()
lines[258] = "        aligned_seen = seen_mask.reindex(labels_df.index).to_numpy().astype(bool)\n"
with open('src/validation.py', 'w') as f:
    f.writelines(lines)
