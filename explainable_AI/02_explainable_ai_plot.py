import os
from Bio import SeqIO
import numpy as np
import matplotlib.pyplot as plt


# --------------------------- SETTINGS ---------------------------

fasta_file = r".\9_test_3D7\3D7_all-proteins.fasta"
weights_txt = r".\11_featurecontributions\BvsC\Feature_Importance_CB_Tetrapeptide.txt"
output_figure = r".\11_featurecontributions\BvsC\0412400_regional_weight_map_with_trace.png"

target_sequence_ids = ["PF3D7_0412700"]

# Font sizes for visualization
TITLE_FONT_SIZE = 16
LABEL_FONT_SIZE = 14
TICK_FONT_SIZE = 12
LEGEND_FONT_SIZE = 12

# --------------------------- LOAD FEATURE WEIGHTS ---------------------------

def load_tetrapeptide_weights(weight_txt_path):
    """
    Loads tetrapeptide weights from a plaintext coefficient file.
    
    Parameters:
    - weight_txt_path: Path to the weight file generated from LinearSVC feature extraction.
    
    Returns:
    - weights: Dictionary mapping tetrapeptides → linear model coefficients.
    """
    weights = {}

    with open(weight_txt_path) as f:
        for line in f:
            if ":" not in line:
                continue
            try:
                name, val = line.strip().split(":")
                weights[name.strip()] = float(val.strip())
            except ValueError:
                # Skip malformed lines
                continue

    return weights


# --------------------------- LOAD SEQUENCES FROM FASTA ---------------------------

def extract_sequences_from_fasta(fasta_path, target_ids):
    """
    Extracts sequences from a FASTA file corresponding to specific record IDs.
    
    Parameters:
    - fasta_path: Path to FASTA file.
    - target_ids: Iterable of sequence IDs to extract.
    
    Returns:
    - seq_dict: { seq_id : amino acid sequence }
    """
    seq_dict = {}

    with open(fasta_path) as handle:
        for record in SeqIO.parse(handle, "fasta"):
            if record.id in target_ids:
                seq_dict[record.id] = str(record.seq)

    # Warn if any requested IDs are missing
    missing = set(target_ids) - set(seq_dict.keys())
    if missing:
        print(f"Warning: Missing FASTA entries: {missing}")

    return seq_dict


# --------------------------- COMPUTE WEIGHTED PROFILE ---------------------------

def compute_tetrapeptide_weight_profile(sequence, weight_dict, max_length=None):
    """
    Generates a per-position weighted importance profile for a sequence based on
    tetrapeptide coefficients from a trained linear SVM.
    
    Parameters:
    - sequence: Amino acid sequence (string)
    - weight_dict: Tetrapeptide → coefficient mapping
    - max_length: Pad/truncate profile to this length (optional)
    
    Returns:
    - scores: Numpy array containing the weighted influence score per AA position
    """
    seq = sequence.upper()
    scores = np.zeros(len(seq))

    # Slide 4-AA window across sequence and accumulate weights
    for i in range(len(seq) - 3):
        tetrapeptide = seq[i:i+4]
        w = weight_dict.get(tetrapeptide, 0.0)

        # Assign weight to the central position of the 4-aa window
        center = i + 2
        if center < len(scores):
            scores[center] += w

    # Optional normalization to fixed length
    if max_length is not None:
        if len(scores) < max_length:
            scores = np.pad(scores, (0, max_length - len(scores)))
        else:
            scores = scores[:max_length]

    return scores


# --------------------------- REGIONAL WEIGHT PLOTTING ---------------------------

def plot_avg_with_CPW(
    seqs_dict,
    weight_dict,
    out_path,
    title=None,
    fixed_length=500,
    y_min=None,
    y_max=None,
    subregion_CPW=(180, 300),
    legend_labels=("Avg Importance", "Full CPW", "Subregion CPW"),
    category_labels=("↑ C", "↓ non-C"),
):
    """
    Computes and visualizes the average tetrapeptide-based decision signal across
    a set of sequences, including CPW (culmulative positional weight) traces for the entire sequence 
    and for a user-specified subregion.
    
    Parameters:
    - seqs_dict: { seq_id : sequence }
    - weight_dict: Tetrapeptide → coefficient weight
    - out_path: Output image file path
    - title: Plot title
    - fixed_length: Length to which profiles are padded/truncated
    - y_min, y_max: Optional y-axis limits
    - subregion_CPW: (start, end) positions for secondary CPW trace
    - legend_labels: Names for plotted curves
    - category_labels: Labels for positive/negative model direction
    """
    
    all_profiles = []

    # Compute individual sequence profiles
    for seq_id, seq in seqs_dict.items():
        profile = compute_tetrapeptide_weight_profile(
            seq,
            weight_dict,
            max_length=fixed_length
        )
        all_profiles.append(profile)

    # Mean & variance of signal
    avg_profile = np.mean(all_profiles, axis=0)
    std_profile = np.std(all_profiles, axis=0)

    # Normalize scale for visualization
    max_val = max(abs(avg_profile.max()), abs(avg_profile.min()))
    if max_val > 0:
        avg_profile /= max_val
        std_profile /= max_val

    # Calculate cumulative CPW (full and subregion)
    CPW_full = np.cumsum(avg_profile)

    sub_start, sub_end = subregion_CPW
    subregion_values = avg_profile[sub_start:sub_end]
    CPW_sub = np.cumsum(subregion_values)
    sub_x = np.arange(sub_start, sub_end)

    # --- Plotting ---
    plt.figure(figsize=(16, 5))

    # Average signal ± std
    plt.plot(avg_profile, label=legend_labels[0], color='blue')
    plt.fill_between(
        range(fixed_length),
        avg_profile - std_profile,
        avg_profile + std_profile,
        alpha=0.2,
        color='blue'
    )

    # Full-sequence CPW
    plt.plot(CPW_full, label=legend_labels[1], color='red', linestyle='--')

    # Subregion CPW trace
    plt.plot(sub_x, CPW_sub, label=legend_labels[2], color='green', linestyle='--')

    plt.axhline(0, color='black', linestyle=':')
    plt.title(title or "Tetrapeptide-Derived Regional Importance with CPW Traces", fontsize=TITLE_FONT_SIZE)
    plt.xlabel("Amino Acid Position", fontsize=LABEL_FONT_SIZE)
    plt.ylabel("Model Influence", fontsize=LABEL_FONT_SIZE)

    # Font size settings
    plt.xticks(fontsize=TICK_FONT_SIZE)
    plt.yticks(fontsize=TICK_FONT_SIZE)
    plt.legend(fontsize=LEGEND_FONT_SIZE)

    # Optional y-limits
    if y_min is not None or y_max is not None:
        plt.ylim(bottom=y_min, top=y_max)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Saved plot to: {out_path}")

# --------------------------- RUN PIPELINE ---------------------------

sequences = extract_sequences_from_fasta(fasta_file, target_sequence_ids)
weights = load_tetrapeptide_weights(weights_txt)

plot_avg_with_CPW(
    seqs_dict=sequences,
    weight_dict=weights,
    out_path=output_figure,
    title="PF3D7_0412700 (upsC) Weighted Regional Signal with Decision CPWs",
    fixed_length=2000,
    y_min=-7.5,
    y_max=20,
    subregion_CPW=(183, 313),
    legend_labels=("Regional SVM Linear Decision Weight", "Total Var CPW", "Tag CPW (183–313)"),
    category_labels=("↑ C", "↓ B")
)
