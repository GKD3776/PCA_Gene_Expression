import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os

# Load data into descriptive variables
status_labels = pd.read_csv('data/class.tsv', header=None, names=['ER_Status'])
gene_map = pd.read_csv('data/columns.tsv', sep='\t', comment='#')
gene_map['GeneSymbol'] = gene_map['GeneSymbol'].astype(str).str.strip()

expr_data = pd.read_csv('data/filtered.tsv', sep='\t')
expr_data.columns = expr_data.columns.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)

# Extract column IDs
xbp1_id = gene_map.loc[gene_map['GeneSymbol'] == 'XBP1', 'ID'].values[0]
gata3_id = gene_map.loc[gene_map['GeneSymbol'] == 'GATA3', 'ID'].values[0]

xbp1_col = str(int(xbp1_id)).strip()
gata3_col = str(int(gata3_id)).strip()

features = expr_data[[gata3_col, xbp1_col]]

# Create masks
is_er_neg = (status_labels['ER_Status'] == 0)
is_er_pos = (status_labels['ER_Status'] == 1)

# Set the new color scheme
color_neg = '#1f77b4' # Deep Blue
color_pos = '#ffcc00' # Vibrant Yellow/Gold

# --- Figure 1a ---
plt.figure(figsize=(7, 5))
plt.scatter(features[is_er_neg][gata3_col], features[is_er_neg][xbp1_col], 
            c=color_neg, label='ER- (0)', s=25, alpha=0.85, edgecolors='black', linewidth=0.5)
plt.scatter(features[is_er_pos][gata3_col], features[is_er_pos][xbp1_col], 
            c=color_pos, label='ER+ (1)', s=25, alpha=0.9, edgecolors='black', linewidth=0.5)

plt.xlabel('GATA3 Expression')
plt.ylabel('XBP1 Expression')
plt.title('Gene Expression Scatter: GATA3 vs XBP1')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)

plot_1a_file = os.path.join(os.getcwd(), 'figure_1a.png')
plt.savefig(plot_1a_file, dpi=300, bbox_inches='tight')
print(f"Saved Figure 1a to: {plot_1a_file}")
plt.close()

# --- Figure 1b ---
pca_model = PCA(n_components=2)
pca_model.fit(features)

plt.figure(figsize=(7, 5))
plt.scatter(features[is_er_neg][gata3_col], features[is_er_neg][xbp1_col], 
            c=color_neg, s=25, alpha=0.85, edgecolors='black', linewidth=0.5)
plt.scatter(features[is_er_pos][gata3_col], features[is_er_pos][xbp1_col], 
            c=color_pos, s=25, alpha=0.9, edgecolors='black', linewidth=0.5)

gata3_avg, xbp1_avg = features.mean()
for variance, vector in zip(pca_model.explained_variance_, pca_model.components_):
    vec_scaled = vector * 2 * np.sqrt(variance) 
    plt.annotate('', xy=(gata3_avg + vec_scaled[0], xbp1_avg + vec_scaled[1]), 
                 xytext=(gata3_avg, xbp1_avg),
                 arrowprops=dict(arrowstyle="->", linewidth=2.0, color='darkred'))

plt.xlabel('GATA3 Expression')
plt.ylabel('XBP1 Expression')
plt.title('Principal Components Projection')
plt.grid(True, linestyle='--', alpha=0.5)

plot_1b_file = os.path.join(os.getcwd(), 'figure_1b.png')
plt.savefig(plot_1b_file, dpi=300, bbox_inches='tight')
print(f"Saved Figure 1b to: {plot_1b_file}")
plt.close()

# --- Figure 1c ---
pc1_data = pca_model.transform(features)[:, 0]

plt.figure(figsize=(7, 3.5))
plt.scatter(pc1_data[is_er_neg], np.zeros(sum(is_er_neg)), 
            c=color_neg, s=25, alpha=0.85, edgecolors='black', linewidth=0.5)
plt.scatter(pc1_data[is_er_pos], np.ones(sum(is_er_pos)), 
            c=color_pos, s=25, alpha=0.9, edgecolors='black', linewidth=0.5)

plt.xlabel('PC1 Projection Value')
plt.yticks([0, 1], ['ER Negative', 'ER Positive'])
plt.ylim(-0.8, 1.8)
plt.title('1D Projection along PC1')
plt.grid(axis='x', linestyle='--', alpha=0.5)

plot_1c_file = os.path.join(os.getcwd(), 'figure_1c.png')
plt.savefig(plot_1c_file, dpi=300, bbox_inches='tight')
print(f"Saved Figure 1c to: {plot_1c_file}")
plt.close()