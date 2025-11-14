# clustering_kmeans.py
# Autor: Kevin Agrada
# Descripción: Clustering de reseñas usando embeddings + KMeans.

from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from datasets import load_dataset
import matplotlib.pyplot as plt

def clustering_embeddings():

    print("Cargando dataset...")
    dataset = load_dataset("imdb")
    
    textos = dataset["train"]["text"][:300]

    print("Generando embeddings...")
    model_emb = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model_emb.encode(textos)

    print("Aplicando KMeans...")
    kmeans = KMeans(n_clusters=2, random_state=42)
    clusters = kmeans.fit_predict(embeddings)

    print("Reduciendo dimensiones (PCA)...")
    pca = PCA(n_components=2)
    puntos = pca.fit_transform(embeddings)

    print("Mostrando gráfica...")
    plt.figure(figsize=(8, 6))
    plt.scatter(puntos[:, 0], puntos[:, 1], c=clusters, cmap="viridis", alpha=0.7)
    plt.title("Clustering de reseñas IMDB usando embeddings")
    plt.xlabel("Componente PCA 1")
    plt.ylabel("Componente PCA 2")
    plt.show()

if __name__ == "__main__":
    clustering_embeddings()
