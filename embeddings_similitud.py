# embeddings_similitud.py
# Autor: Kevin Agrada
# Descripción: Cálculo de similitud semántica entre textos usando embeddings.

from sentence_transformers import SentenceTransformer, util

def calcular_similitud():
    model_emb = SentenceTransformer('all-MiniLM-L6-v2')

    texto1 = "This movie was amazing, I loved every moment."
    texto2 = "A fantastic film with great acting and story."
    texto3 = "Terrible movie, the worst I have seen."

    emb1 = model_emb.encode(texto1, convert_to_tensor=True)
    emb2 = model_emb.encode(texto2, convert_to_tensor=True)
    emb3 = model_emb.encode(texto3, convert_to_tensor=True)

    print("\n--- Similitud Semántica ---")
    print("Similitud texto1-texto2:", util.cos_sim(emb1, emb2).item())
    print("Similitud texto1-texto3:", util.cos_sim(emb1, emb3).item())

if __name__ == "__main__":
    calcular_similitud()
