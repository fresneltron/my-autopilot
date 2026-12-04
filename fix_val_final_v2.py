lines = open('src/validation.py').readlines()
# Set correct structure
new_lines = []
for i, line in enumerate(lines):
    if i == 258:
        new_lines.append("        aligned_seen = seen_mask.reindex(labels_df.index).to_numpy().astype(bool)\n")
    elif i == 259:
        continue # skip old
    elif 260 <= i <= 275:
        new_lines.append("    " + line[4:]) # fix indent
    else:
        new_lines.append(line)

with open('src/validation.py', 'w') as f:
    f.writelines(new_lines)
