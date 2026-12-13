from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('Document Loader/mini_proj_pdf.pdf')

docs = loader.load()

# print(docs)

print(type(docs))
print(len(docs))

print(docs[0])
print(type(docs[0]))