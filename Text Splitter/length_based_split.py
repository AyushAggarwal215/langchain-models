from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('Document Loader/mini_proj_pdf.pdf')

# text = """This is a long text that needs to be split into smaller chunks. The text splitter will help in breaking down the text into manageable pieces for further processing. Each chunk will be of a specified length, making it easier to handle and analyze the content effectively."""
docs = loader.load()

text_splitter = CharacterTextSplitter(chunk_size=50, chunk_overlap=0, separator='')

# chunks = text_splitter.split_text(text)
# print(f"Number of chunks: {len(chunks)}")
# print(chunks)

results = text_splitter.split_documents(docs)
print(results[0].page_content)