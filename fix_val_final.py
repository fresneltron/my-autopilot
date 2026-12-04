lines = open('src/validation.py').readlines()
# Remove line 258 and fix indentation
lines[258] = "        aligned_seen = seen_mask.reindex(labels_df.index).to_numpy().astype(bool)\n"
# Delete the redundant line
del lines[259]
# Fix indentation of the for loop block
for i in range(259, 269):
    lines[i] = "    " + lines[i]
with open('src/validation.py', 'w') as f:
    f.writelines(lines)
