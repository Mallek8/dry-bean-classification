"""
Script principal pour exécuter le pipeline complet de classification des haricots secs.
Ce script automatise l'ensemble du processus : exploration, prétraitement, classification,
optimisation et post-traitement.
"""

import os
import sys
import time
from datetime import datetime

def print_header(title):
    """Affiche un en-tête formaté."""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")

def print_section(title):
    """Affiche un titre de section."""
    print("\n" + "-"*80)
    print(f"  {title}")
    print("-"*80 + "\n")

def main():
    """Fonction principale qui exécute le pipeline complet."""
    
    start_time = time.time()
    
    print_header("🫘 DRY BEAN CLASSIFICATION - PIPELINE COMPLET")
    print(f"Démarrage: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Créer le dossier results s'il n'existe pas
    os.makedirs('results', exist_ok=True)
    os.makedirs('results/plots', exist_ok=True)
    os.makedirs('results/calibration', exist_ok=True)
    os.makedirs('results/ensemble', exist_ok=True)
    os.makedirs('results/error_analysis', exist_ok=True)
    os.makedirs('results/tsne', exist_ok=True)
    
    try:
        # 1. Exploration des données
        print_section("1️⃣  EXPLORATION DES DONNÉES")
        print("Exécution de data_exploration.py...")
        import data_exploration
        print("✓ Exploration des données terminée\n")
        
        # 2. Prétraitement
        print_section("2️⃣  PRÉTRAITEMENT DES DONNÉES")
        print("Exécution de preprocessing_v2.py...")
        import preprocessing_v2
        print("✓ Prétraitement terminé\n")
        
        # 3. Test initial des classifieurs
        print_section("3️⃣  TEST INITIAL DES CLASSIFIEURS")
        print("Exécution de test_classifiers.py...")
        import test_classifiers
        test_classifiers.main()
        print("✓ Test initial terminé\n")
        
        # 4. Validation croisée
        print_section("4️⃣  VALIDATION CROISÉE")
        print("Exécution de cross_validation.py...")
        import cross_validation
        cross_validation.main()
        print("✓ Validation croisée terminée\n")
        
        # 5. Optimisation des hyperparamètres
        print_section("5️⃣  OPTIMISATION DES HYPERPARAMÈTRES")
        print("Exécution de hyperparameter_optimization.py...")
        import hyperparameter_optimization
        hyperparameter_optimization.main()
        print("✓ Optimisation des hyperparamètres terminée\n")
        
        # 6. Post-traitement
        print_section("6️⃣  POST-TRAITEMENT")
        print("Exécution de post_processing.py...")
        import post_processing
        post_processing.main()
        print("✓ Post-traitement terminé\n")
        
        # 7. Visualisation t-SNE
        print_section("7️⃣  VISUALISATION T-SNE")
        print("Exécution de tsne_visualization.py...")
        import tsne_visualization
        tsne_visualization.main()
        print("✓ Visualisations t-SNE générées\n")
        
        # Résumé final
        end_time = time.time()
        execution_time = end_time - start_time
        
        print_header("✅ PIPELINE TERMINÉ AVEC SUCCÈS")
        print(f"Temps d'exécution total: {execution_time/60:.2f} minutes ({execution_time:.2f} secondes)")
        print(f"Fin: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\n📊 Tous les résultats ont été sauvegardés dans le dossier 'results/'")
        print("📈 Consultez les visualisations et les fichiers CSV pour les résultats détaillés.\n")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrompu par l'utilisateur.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Erreur lors de l'exécution du pipeline: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

