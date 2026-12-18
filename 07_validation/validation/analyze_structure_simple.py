"""
analyze_structure_simple.py

Performs secondary structure analysis using a pure Python implementation of the Nussinov algorithm.
This is a fallback since ViennaRNA is not available on Windows Conda.

Metrics:
1. Max Base Pairs: Maximum number of possible base pairs.
2. Folding Ratio: (2 * Max Pairs) / Sequence Length. Higher = more structured.
3. Dot-Bracket: Predicted secondary structure string.

Input: CSV with 'sequence' column.
Output: Updated CSV.
"""

import pandas as pd
import argparse
import numpy as np
from pathlib import Path

import re

def nussinov(sequence):
    """
    Pure Python implementation of Nussinov algorithm for RNA/DNA folding.
    Returns (max_pairs, structure_string).
    """
    n = len(sequence)
    dp = np.zeros((n, n), dtype=int)

    # Base pairing rules (DNA)
    pairs = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G', 'N': 'N'}

    # Fill DP table
    for k in range(1, n):
        for i in range(n - k):
            j = i + k

            # Case 1: Unpaired j
            scores = [dp[i, j-1]]

            # Case 2: Pair i, j
            if pairs.get(sequence[i]) == sequence[j]:
                scores.append(dp[i+1, j-1] + 1)
            else:
                scores.append(dp[i+1, j-1]) # No pair penalty, just skip

            # Case 3: Split
            for k_split in range(i+1, j):
                scores.append(dp[i, k_split] + dp[k_split+1, j])

            dp[i, j] = max(scores)

    # Backtrack to get structure
    structure = ["."] * n

    def backtrack(i, j):
        if i >= j:
            return

        if dp[i, j] == dp[i, j-1]:
            backtrack(i, j-1)
        elif pairs.get(sequence[i]) == sequence[j] and dp[i, j] == dp[i+1, j-1] + 1:
            structure[i] = "("
            structure[j] = ")"
            backtrack(i+1, j-1)
        else:
            for k in range(i+1, j):
                if dp[i, j] == dp[i, k] + dp[k+1, j]:
                    backtrack(i, k)
                    backtrack(k+1, j)
                    return

    backtrack(0, n-1)
    return dp[0, n-1], "".join(structure)

def check_end_protection(structure, window=3):
    """
    Checks if the 5' and 3' ends are protected by base pairing.
    Returns a score (0-1) representing protection level.
    Exonucleases degrade from ends. Paired ends (part of stems) are more resistant.
    """
    if not structure:
        return 0.0

    n = len(structure)
    if n < window * 2:
        return 0.0

    # Check first 'window' bases (5' end)
    # Protected if it's '(' or ')' (meaning it's paired)
    five_prime_protected = sum(1 for c in structure[:window] if c != '.')

    # Check last 'window' bases (3' end)
    three_prime_protected = sum(1 for c in structure[-window:] if c != '.')

    # Calculate simple score: fraction of protected bases in the terminal windows
    return (five_prime_protected + three_prime_protected) / (window * 2)

def count_cpg(sequence):
    """
    Counts CpG dinucleotides.
    High CpG content in DNA aptamers can be immunogenic (TLR9 agonist).
    """
    return sequence.count('CG')

def check_g_quadruplex(sequence):
    """
    Detects potential G-quadruplex motifs.
    Supports classic G3+ tracts and G2 (thrombin aptamer-like) tracts.
    """
    seq = sequence.upper()
    # Classic: G3+ tracts
    pattern_g3 = r"G{3,}.{1,7}G{3,}.{1,7}G{3,}.{1,7}G{3,}"
    # TBA-like: G2+ tracts
    pattern_g2 = r"G{2,}.{1,7}G{2,}.{1,7}G{2,}.{1,7}G{2,}"
    return bool(re.search(pattern_g3, seq)) or bool(re.search(pattern_g2, seq))

def analyze_folding(seq):
    # Basic cleaning
    clean_seq = seq.replace('U', 'T').replace('N', 'A') # Treat N as A for simplicity or ignore
    pairs, structure = nussinov(clean_seq)
    ratio = (2 * pairs) / len(seq)

    # Advanced Bio-checks
    end_protection = check_end_protection(structure)
    cpg_count = count_cpg(clean_seq)
    has_g4 = check_g_quadruplex(clean_seq)
    # If G4 is detected but Nussinov fails to find pairs, avoid returning a misleading zero
    if has_g4 and pairs == 0:
        ratio = max(ratio, 0.35)
        if not structure:
            structure = "G4"

    return pd.Series([pairs, ratio, structure, end_protection, cpg_count, has_g4])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_csv', required=True)
    parser.add_argument('--output_csv', default=None)
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    if not input_path.exists():
        print(f"Error: {input_path} not found.")
        return

    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} sequences.")

    print("Running Advanced Structural & Stability Analysis...")
    # Apply to all sequences
    # Note: Nussinov is O(N^3), might be slow for very long sequences, but aptamers are short (<100).
    df[['nussinov_pairs', 'folding_ratio', 'structure', 'end_protection_score', 'cpg_count', 'has_g4']] = df['sequence'].apply(analyze_folding)

    # Filter suggestions
    # 1. Structure: Folding ratio > 0.4 (Stable scaffold)
    # 2. Safety: CpG count <= 2 (Low immunogenicity risk, arbitrary threshold but common heuristic)
    # 3. Stability: End protection > 0.5 OR Has G4 (G4s are very stable even if ends are loose)

    df['pass_structure_filter'] = df['folding_ratio'] >= 0.4
    df['pass_safety_filter'] = df['cpg_count'] <= 2
    df['pass_stability_filter'] = (df['end_protection_score'] >= 0.5) | df['has_g4']

    # Combined "Elite" candidate flag
    df['is_elite_candidate'] = df['pass_structure_filter'] & df['pass_safety_filter'] & df['pass_stability_filter']

    # Save
    out_path = args.output_csv if args.output_csv else input_path
    df.to_csv(out_path, index=False)

    print(f"Analysis complete. Updated: {out_path}")

    print("\n--- Summary Statistics ---")
    print(f"Total Sequences: {len(df)}")
    print(f"Passed Structure Filter (Ratio > 0.4): {df['pass_structure_filter'].sum()}")
    print(f"Passed Safety Filter (Low CpG): {df['pass_safety_filter'].sum()}")
    print(f"Passed Stability Filter (End Protect/G4): {df['pass_stability_filter'].sum()}")
    print(f"ELITE CANDIDATES (All Pass): {df['is_elite_candidate'].sum()}")

    if df['is_elite_candidate'].sum() > 0:
        print("\nTop 5 Elite Candidates (sorted by folding ratio):")
        print(df[df['is_elite_candidate']].sort_values('folding_ratio', ascending=False).head(5)[['sequence', 'folding_ratio', 'structure', 'end_protection_score']])
    else:
        print("\nNo Elite candidates found. Consider relaxing thresholds.")

if __name__ == "__main__":
    main()
