"""
Script pour générer un rapport automatique des résultats du projet.
Crée un rapport HTML avec toutes les visualisations et métriques.
"""

import os
import pandas as pd
from datetime import datetime
import glob

def generate_html_report():
    """Génère un rapport HTML complet des résultats."""
    
    report_html = f"""
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Rapport - Dry Bean Classification</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            margin: 0;
            padding: 20px;
            background-color: #f4f4f4;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 0 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            border-left: 4px solid #3498db;
            padding-left: 10px;
        }}
        .summary {{
            background-color: #ecf0f1;
            padding: 20px;
            border-radius: 5px;
            margin: 20px 0;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #3498db;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .image-container {{
            text-align: center;
            margin: 20px 0;
        }}
        .image-container img {{
            max-width: 100%;
            height: auto;
            border: 1px solid #ddd;
            border-radius: 5px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        .badge {{
            display: inline-block;
            padding: 5px 10px;
            border-radius: 3px;
            font-size: 0.9em;
            margin: 5px;
        }}
        .badge-success {{
            background-color: #27ae60;
            color: white;
        }}
        .badge-info {{
            background-color: #3498db;
            color: white;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            color: #7f8c8d;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🫘 Rapport de Classification des Haricots Secs</h1>
        
        <div class="summary">
            <p><strong>Date de génération:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>Projet:</strong> Dry Bean Classification - Machine Learning</p>
        </div>
"""
    
    # Ajouter les résultats des classifieurs
    try:
        if os.path.exists('results/optimized_classifier_results.csv'):
            df_results = pd.read_csv('results/optimized_classifier_results.csv')
            report_html += """
        <h2>📊 Résultats des Classifieurs Optimisés</h2>
        <table>
            <tr>
                <th>Classifieur</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>Temps (s)</th>
            </tr>
"""
            for _, row in df_results.iterrows():
                report_html += f"""
            <tr>
                <td>{row['name']}</td>
                <td>{row['accuracy']:.4f}</td>
                <td>{row['precision']:.4f}</td>
                <td>{row['recall']:.4f}</td>
                <td>{row['f1']:.4f}</td>
                <td>{row['execution_time']:.2f}</td>
            </tr>
"""
            report_html += """
        </table>
"""
    except Exception as e:
        report_html += f"<p>⚠️ Erreur lors du chargement des résultats: {e}</p>"
    
    # Ajouter les images disponibles
    report_html += """
        <h2>📈 Visualisations</h2>
"""
    
    # Liste des images à inclure
    image_paths = [
        ('results/plots/optimized_classifier_comparison.png', 'Comparaison des Classifieurs Optimisés'),
        ('results/plots/optimized_metrics_comparison.png', 'Comparaison des Métriques'),
        ('results/tsne/tsne_visualization_perp30.png', 'Visualisation t-SNE (perplexité=30)'),
        ('results/pca_explained_variance.png', 'Variance Expliquée par PCA'),
    ]
    
    for img_path, title in image_paths:
        if os.path.exists(img_path):
            report_html += f"""
        <div class="image-container">
            <h3>{title}</h3>
            <img src="{img_path}" alt="{title}">
        </div>
"""
    
    report_html += f"""
        <div class="footer">
            <p>Rapport généré automatiquement le {datetime.now().strftime('%Y-%m-%d à %H:%M:%S')}</p>
            <p>Projet: Dry Bean Classification | Machine Learning</p>
        </div>
    </div>
</body>
</html>
"""
    
    # Sauvegarder le rapport
    report_path = 'results/report.html'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_html)
    
    print(f"✓ Rapport HTML généré: {report_path}")
    return report_path

def main():
    """Fonction principale."""
    print("\n" + "="*80)
    print("  GÉNÉRATION DU RAPPORT AUTOMATIQUE")
    print("="*80)
    
    if not os.path.exists('results'):
        print("⚠️  Le dossier 'results' n'existe pas. Exécutez d'abord le pipeline.")
        return
    
    report_path = generate_html_report()
    print(f"\n✅ Rapport généré avec succès!")
    print(f"📄 Ouvrez le fichier '{report_path}' dans votre navigateur pour voir le rapport complet.\n")

if __name__ == "__main__":
    main()

