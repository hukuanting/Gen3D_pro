import pandas as pd
import numpy as np

df = pd.read_parquet('03_training_data/finetune/metadata.parquet')
print('Shape:', df.shape)
print('Columns:', list(df.columns))
print()
if 'branch' in df.columns:
    print('Branches:', df['branch'].value_counts().to_dict())
if 'aptamer_sequence_model' in df.columns:
    print('Unique sequences:', df['aptamer_sequence_model'].nunique())
    lens = df['aptamer_sequence_model'].str.len()
    print('Sequence length stats:')
    print(lens.describe())
    print()
    print('Sample sequences (first 5):')
    for s in df['aptamer_sequence_model'].head(5):
        print(f'  len={len(s)}: {s[:60]}...' if len(s) > 60 else f'  len={len(s)}: {s}')
if 'kd_nm' in df.columns:
    kd = pd.to_numeric(df['kd_nm'], errors='coerce')
    print(f'\nKD stats (non-null): {kd.notna().sum()} / {len(df)}, mean={kd.mean():.2f}, median={kd.median():.2f}')
if 'has_kd_supervision' in df.columns:
    print(f'Has KD supervision: {(df["has_kd_supervision"] > 0).sum()} / {len(df)}')
