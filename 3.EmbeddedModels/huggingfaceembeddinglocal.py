from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')


texts = ["Hello world", "Goodbye world"]

vector = embeddings.embed_query(texts[0])

print(str(vector))