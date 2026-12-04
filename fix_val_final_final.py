lines = open('src/validation.py').readlines()
# Clean everything after line 256
new_lines = lines[:257]
new_lines.append("    if seen_mask is not None:\n")
new_lines.append("        aligned_seen = seen_mask.reindex(labels_df.index).to_numpy().astype(bool)\n")
new_lines.append("        for label, sub_mask in [(\"seen\", aligned_seen), (\"unseen\", ~aligned_seen)]:\n")
new_lines.append("            sub_bin = y_bin.to_numpy() & sub_mask\n")
new_lines.append("            sub_all = sub_mask\n")
new_lines.append("            if sub_all.sum() > 0 and sub_bin.sum() > 0:\n")
new_lines.append("                sub_ap = float(average_precision_score(y_bin[sub_all], merged.loc[sub_all, \"risk_7d\"]))\n")
new_lines.append("                sub_f1 = float(f1_score(merged.loc[sub_bin, target_col], merged.loc[sub_bin, \"fault_type\"], labels=FAULT_CODES, average=\"macro\", zero_division=0))\n")
new_lines.append("                result[f\"{label}_ap\"] = sub_ap\n")
new_lines.append("                result[f\"{label}_macro_f1\"] = sub_f1\n")
new_lines.append("    return result\n")

with open('src/validation.py', 'w') as f:
    f.writelines(new_lines)
