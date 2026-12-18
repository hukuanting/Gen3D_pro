import numpy as np
import os

# --- Configuration ---
# You can change this path to inspect a different file.
NPY_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '03_training_data', 'processed_complexes', 'final_npy')
# -------------------

def inspect_grid(npy_path):
    """Loads a .npy file and prints statistics for each feature channel."""
    if not os.path.exists(npy_path):
        print(f"Error: File not found at {npy_path}")
        return

    try:
        data = np.load(npy_path)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    print(f"--- Inspecting: {os.path.basename(npy_path)} ---")
    print(f"Shape: {data.shape}")

    if data.ndim != 4 or data.shape[0] != 7:
        print("Warning: Data shape is not the expected (7, D, H, W). Printing stats for axis 0.")

    labels = [
        'Electrostatics', 'Hydrophobicity', 'SASA',
        'Pocket', 'H-Donor', 'H-Acceptor', 'Interface'
    ]

    for i in range(data.shape[0]):
        channel_data = data[i]
        label = labels[i] if i < len(labels) else 'Unknown'
        
        # Check if channel is all zeros, which can skew stats
        if not np.any(channel_data):
            print(f"\n--- Channel {i} ({label}) ---")
            print("  Channel is all zeros.")
            continue

        print(f"\n--- Channel {i} ({label}) ---")
        print(f"  Min:  {np.min(channel_data):>12.4f}")
        print(f"  Max:  {np.max(channel_data):>12.4f}")
        print(f"  Mean: {np.mean(channel_data):>12.4f}")
        print(f"  Std:  {np.std(channel_data):>12.4f}")

if __name__ == "__main__":

    i=0
    for file in os.listdir(NPY_DATA_DIR):
        if file.endswith('.npy'):
            i+=1
            inspect_grid(os.path.join(NPY_DATA_DIR, file))

            if i==10:
                break
