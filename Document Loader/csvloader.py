from langchain_community.document_loaders import CSVLoader

loader = CSVLoader('Document Loader\ \sample.csv', encoding='utf8')

data = loader.load()

print(len(data))