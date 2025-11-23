from langchain_text_splitters import RecursiveCharacterTextSplitter

def get_chunker():
    return RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
        separators=["\n## ", "\n# ", "\n", " ", ""]
    )
