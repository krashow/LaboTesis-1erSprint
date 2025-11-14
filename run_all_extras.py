# run_all_extras.py
# Ejecuta todos los módulos extra de la tesis.

import embeddings_similitud
import optuna_importancia
import clustering_kmeans

if __name__ == "__main__":
    print("\n=== Ejecutando Extra 1 ===")
    embeddings_similitud.calcular_similitud()

    print("\n=== Ejecutando Extra 2 ===")
    # optuna_importancia se ejecuta solo al importarlo

    print("\n=== Ejecutando Extra 3 ===")
    clustering_kmeans.clustering_embeddings()
