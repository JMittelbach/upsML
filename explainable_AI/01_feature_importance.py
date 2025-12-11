import os
from collections import Counter
from sklearn.svm import LinearSVC
from sklearn.model_selection import cross_val_score
from joblib import dump
from Bio import SeqIO
from Bio.Seq import Seq
import numpy as np
import matplotlib.pyplot as plt
import optuna

# --------------------------- SETTINGS ---------------------------
fasta_file = r".\6.5_dedup\0_blast_all\var_unique_sequences.fasta"
text_file_path = r".\7_training_data\combined_annotation_abce.txt"
outdir = r".\11_featurecontributions\BvsC"


train_test_random_state = 42
composition = "tetrapeptide"
kernel = "linear"
filtered_categories = ["C", "B"]
categories_str = "".join(filtered_categories)
output_report_file = rf".\var_classification_report_{categories_str}.txt"

# --------------------------- UTILITY FUNCTIONS ---------------------------
def translate_sequence(sequence):
    """Translates nucleotide to amino acid if needed."""
    if all(nuc in 'ATCGUatcgu' for nuc in sequence):
        return str(Seq(sequence).translate(to_stop=True))
    return str(sequence)

def calculate_tetrapeptide_counts(sequence):
    """Returns tetrapeptide count vector for a given sequence."""
    sequence = translate_sequence(sequence)
    tetrapeptides = [sequence[i:i+4] for i in range(len(sequence) - 3)]
    tetrapeptide_count = Counter(tetrapeptides)
    return [tetrapeptide_count[t] for t in all_tetrapeptides]


def f_importances(coef, names, composition_name, out_dir, num_features=10):
    """
    Visualizes top and bottom features based on importance, and saves all coefficients to a text file.
    
    Parameters:
    - coef: Coefficients from a linear model
    - names: List of feature names
    - composition_name: Name of the composition ("tetrapeptide", etc.)
    - out_dir: Directory to save output files
    - num_features: Number of top and bottom features to plot in the figure
    """
    if composition_name == "tetrapeptide":
        composition_name = "Tetrapeptide"

    # Sort features by importance
    imp, names = zip(*sorted(zip(coef, names)))

    # Save ALL feature importances to a text file
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"Feature_Importance_{categories_str}_{composition_name}.txt")
    with open(out_path, "w") as f:
        f.write(f"Feature Importance for {categories_str} {composition_name}\n")
        f.write("=" * 60 + "\n")
        f.write("NOTE:\n")
        f.write(f"  > Positive values indicate features that push prediction toward: '{filtered_categories[0]}'\n")
        f.write(f"  > Negative values indicate features that push prediction toward: '{filtered_categories[1]}'\n")
        f.write("=" * 60 + "\n\n")
        for name, importance in zip(names, imp):
            f.write(f"{name}: {importance}\n")

    # Plot only top and bottom N features
    num_features = min(num_features, len(names) // 2)
    if num_features == 0:
        print("Not enough features to display.")
        return

    selected_indices = list(range(num_features)) + list(range(-num_features, 0))
    imp_selected = [imp[i] for i in selected_indices]
    names_selected = [names[i] for i in selected_indices]

    # Plot
    fig_height = max(6, len(names_selected) * 0.2)
    plt.figure(figsize=(12, fig_height))
    plt.barh(range(len(names_selected)), imp_selected, align='center')
    plt.yticks(range(len(names_selected)), names_selected)
    plt.xlabel('Coefficient Value')
    plt.ylabel('Features')
    plt.title(f'Top and Bottom {len(names_selected)} {categories_str} {composition_name} Feature Importances')

    # Save plot
    out_fig = os.path.join(out_dir, f"Feature_Importance_plot_{categories_str}_{composition_name}.png")
    plt.savefig(out_fig, dpi=300, bbox_inches='tight')
    plt.close()

# --------------------------- DEFINE TETRAPEPTIDES ---------------------------
all_amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
all_tetrapeptides = [
    a1 + a2 + a3 + a4
    for a1 in all_amino_acids
    for a2 in all_amino_acids
    for a3 in all_amino_acids
    for a4 in all_amino_acids
]

# --------------------------- PARSE INPUT FILES ---------------------------
# Load annotations
ups_categories = {}
with open(text_file_path) as cat_file:
    for line in cat_file:
        parts = line.strip().split("\t")
        ups_categories[parts[0]] = parts[1]

# Filter categories
filtered_ups_categories = {
    seq_id: category for seq_id, category in ups_categories.items()
    if category in filtered_categories
}

# Extract sequences & features
var_gene = {}
with open(fasta_file) as in_file:
    for record in SeqIO.parse(in_file, "fasta"):
        if record.id in filtered_ups_categories:
            var_gene[record.id] = calculate_tetrapeptide_counts(record.seq)

# Prepare data arrays
X = []
y = []
for seq_id, vec in var_gene.items():
    X.append(vec)
    y.append(filtered_ups_categories[seq_id])

X_array = np.array(X)
y_array = np.array(y)

print(f"Loaded {len(X_array)} sequences with {len(X_array[0])} features.")

# --------------------------- OPTUNA OPTIMIZATION ---------------------------
def objective(trial):
    C = trial.suggest_loguniform("C", 1e-5, 10.0)
    clf = LinearSVC(C=C, dual='auto', max_iter=10000)
    scores = cross_val_score(clf, X_array, y_array, cv=5, scoring='accuracy')
    return scores.mean()

print("Running Optuna optimization...")
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)

best_C = study.best_params["C"]
print(f"Best C: {best_C}")

# --------------------------- FINAL MODEL TRAINING ---------------------------
clf = LinearSVC(C=best_C, dual='auto')
clf.fit(X_array, y_array)

# Save model
model_filename = f"{composition}_{kernel}_optuna.joblib"
model_path = os.path.join(outdir, model_filename)
dump(clf, model_path)
print(f"Final model saved to: {model_path}")

# --------------------------- FEATURE IMPORTANCE VISUALIZATION ---------------------------
feature_names = all_tetrapeptides
weights = clf.coef_[0] # The learned feature weights (one per tetrapeptide)
f_importances(weights, feature_names, composition, outdir, num_features=25)
print("Feature importance saved.")

