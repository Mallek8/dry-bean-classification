import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os
from sklearn.model_selection import train_test_split

# Créer des dossiers pour les résultats s'ils n'existent pas
os.makedirs('results', exist_ok=True)
os.makedirs('results/tsne', exist_ok=True)

def load_data():
    """
    Charge et prépare les données.
    
    Returns:
        tuple: (X, y) - Caractéristiques et étiquettes
    """
    print("Chargement du dataset Dry Bean Dataset...")
    
    df = pd.read_csv('Dry_Bean_Dataset.csv')
    
    # Conversion des colonnes numériques en float
    for col in df.columns[:-1]:  # Toutes les colonnes sauf la dernière (Class)
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    print(f"Dataset chargé: {df.shape[0]} échantillons, {df.shape[1]-1} caractéristiques")
    
    # Séparation des caractéristiques et des étiquettes
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    return X, y

def visualize_tsne(X, y, perplexity=30, learning_rate=200):
    """
    Crée et visualise une projection t-SNE des données.
    
    Args:
        X (array-like): Caractéristiques
        y (array-like): Étiquettes
        perplexity (int): Paramètre de perplexité pour t-SNE
        learning_rate (int): Taux d'apprentissage pour t-SNE
    """
    print(f"Création d'une visualisation t-SNE (perplexité={perplexity}, learning_rate={learning_rate})...")
    
    # Standardiser les données
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Réduire la dimensionnalité avec PCA (pré-traitement pour t-SNE)
    pca = PCA(n_components=0.95)  # Garder 95% de la variance
    X_pca = pca.fit_transform(X_scaled)
    print(f"Dimensions après PCA: {X_pca.shape[1]} composantes ({pca.explained_variance_ratio_.sum():.2f} de variance expliquée)")
    
    # Appliquer t-SNE
    tsne = TSNE(n_components=2, perplexity=perplexity, learning_rate=learning_rate, random_state=42)
    X_tsne = tsne.fit_transform(X_pca)
    
    # Créer un DataFrame pour la visualisation
    tsne_df = pd.DataFrame({
        'x': X_tsne[:, 0],
        'y': X_tsne[:, 1],
        'class': y
    })
    
    # Visualiser les résultats
    plt.figure(figsize=(12, 10))
    
    # Utiliser un style plus moderne
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # Tracer les points avec des couleurs différentes par classe
    sns.scatterplot(data=tsne_df, x='x', y='y', hue='class', palette='viridis', s=80, alpha=0.7)
    
    plt.title(f't-SNE Visualization of Dry Bean Dataset (perplexity={perplexity})', fontsize=16)
    plt.xlabel('t-SNE Dimension 1', fontsize=14)
    plt.ylabel('t-SNE Dimension 2', fontsize=14)
    plt.legend(title='Bean Class', title_fontsize=12, fontsize=10, loc='best')
    
    # Ajouter des annotations pour chaque classe
    for class_name in y.unique():
        class_points = tsne_df[tsne_df['class'] == class_name]
        centroid_x = class_points['x'].mean()
        centroid_y = class_points['y'].mean()
        plt.annotate(class_name, (centroid_x, centroid_y), fontsize=12, 
                     fontweight='bold', alpha=0.8, 
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(f'results/tsne/tsne_visualization_perp{perplexity}.png', dpi=300)
    plt.close()
    
    print(f"Visualisation t-SNE sauvegardée dans 'results/tsne/tsne_visualization_perp{perplexity}.png'")

def main():
    """
    Fonction principale du programme.
    """
    print("*"*80)
    print("* Visualisation t-SNE du Dry Bean Dataset *")
    print("*"*80)
    
    # Chargement des données
    X, y = load_data()
    
    # Créer plusieurs visualisations t-SNE avec différentes valeurs de perplexité
    perplexities = [5, 30, 50, 100]
    for perplexity in perplexities:
        visualize_tsne(X, y, perplexity=perplexity)
    
    # Créer une visualisation t-SNE des données après réduction PCA
    print("\nCréation d'une visualisation t-SNE après réduction PCA significative...")
    
    # Standardiser les données
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Appliquer PCA pour ne garder que 3 composantes
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)
    print(f"Réduction à 3 composantes principales ({pca.explained_variance_ratio_.sum():.2f} de variance expliquée)")
    
    # Visualiser les 3 composantes principales en 3D
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Convertir y en codes de couleur
    classes = y.unique()
    class_to_color = {cls: i for i, cls in enumerate(classes)}
    colors = [class_to_color[cls] for cls in y]
    
    # Tracer les points en 3D
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=colors, cmap='viridis', s=50, alpha=0.7)
    
    # Ajouter une légende
    legend1 = ax.legend(scatter.legend_elements()[0], classes,
                        title="Bean Classes", loc="upper right")
    ax.add_artist(legend1)
    
    ax.set_title('PCA 3D Visualization of Dry Bean Dataset', fontsize=16)
    ax.set_xlabel('Principal Component 1', fontsize=14)
    ax.set_ylabel('Principal Component 2', fontsize=14)
    ax.set_zlabel('Principal Component 3', fontsize=14)
    
    plt.tight_layout()
    plt.savefig('results/tsne/pca_3d_visualization.png', dpi=300)
    plt.close()
    
    print("Visualisation PCA 3D sauvegardée dans 'results/tsne/pca_3d_visualization.png'")
    
    # Appliquer t-SNE sur les données réduites par PCA
    visualize_tsne(X_pca, y, perplexity=30, learning_rate=150)
    
    print("\nToutes les visualisations ont été générées avec succès.")

if __name__ == "__main__":
    main() 