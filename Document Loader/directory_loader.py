from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path = 'directory-path',
    glob = '*.pdf',
    loader_cls = PyPDFLoader
)

docs = loader.load()

print(type(docs))
print(len(docs))

docs1 = loader.load()  #loads at once so takes time ar beginning but then loads all the docs at once also more memory intensive
for doc in docs1:
    print(doc)

docs2 = loader.lazy_load #loads one doc at a time so takes time for each doc but less memory intensive
for doc in docs2:
    print(doc)
