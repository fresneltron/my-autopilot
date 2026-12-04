import sys, os
from pathlib import Path

# Add project root to sys.path to resolve local imports like 'validate'
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from validate import validate, CODES

def evaluate(pred_path, label_path='test_labels.csv'):
    if not os.path.exists(pred_path):
        print(f"Error: Prediction file '{pred_path}' not found.", file=sys.stderr)
        sys.exit(1)
        
    p = validate(pred_path)
    
    if not os.path.exists(label_path):
        print(f"Notice: Ground truth labels file '{label_path}' is not present in workspace (held out by hackathon organizers for platform evaluation).")
        print("Predictions file format successfully validated by validate.py!")
        print("To compute local AP and Macro-F1, supply test labels as second argument: python evaluate.py predictions.csv path_to_labels.csv")
        return
        
    y = pd.read_csv(label_path).merge(p, on='row_id', validate='one_to_one')
    mask = y.fault_7d != 'healthy'
    ap = average_precision_score(mask, y.risk_7d)
    macro_f1 = f1_score(y.loc[mask, 'fault_7d'], y.loc[mask, 'fault_type'], labels=CODES[1:], average='macro', zero_division=0)
    print(f"AP (risk_7d): {ap:.6f}")
    print(f"Macro-F1 (fault_type): {macro_f1:.6f}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python evaluate.py predictions.csv [test_labels.csv]")
        sys.exit(1)
    label_file = sys.argv[2] if len(sys.argv) > 2 else 'test_labels.csv'
    evaluate(sys.argv[1], label_file)
