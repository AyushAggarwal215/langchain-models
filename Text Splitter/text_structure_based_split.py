from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """This is a long text that needs to be split into smaller chunks. The text splitter will help in breaking down the text into manageable pieces for further processing. Each chunk will be of a specified length, making it easier to handle and analyze the content effectively."""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=0,
    # separators=["\n\n", "\n", " ", ""]
)
chunks = splitter.split_text(text)
print(f"Number of chunks: {len(chunks)}")
print(chunks)
