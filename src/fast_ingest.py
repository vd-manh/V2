import os
import shutil
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Cấu hình đường dẫn
PDF_PATH = r"C:\Py\v2\data\my_doc" # Mạnh nhớ kiểm tra thư mục này có file PDF không nhé
DB_PATH = r"C:\Py\v2\vector_db\class_12_unified_vector_db"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

def run_ingest():
    print("--- 1. Khởi tạo Embedding Model ---")
    embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)

    print(f"--- 2. Đang đọc PDF từ: {PDF_PATH} ---")
    if not os.path.exists(PDF_PATH):
        os.makedirs(PDF_PATH)
        return 0

    loader = PyPDFDirectoryLoader(PDF_PATH)
    documents = loader.load()
    
    if not documents:
        print("LỖI: Không tìm thấy file PDF nào trong thư mục!")
        return 0

    print(f"--- 3. Đang chia nhỏ văn bản... ---")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    splits = text_splitter.split_documents(documents)
    
    print(f"--- 4. Đang nạp {len(splits)} đoạn vào Database ---")
    
    # KẾT NỐI VÀ XÓA CŨ TRƯỚC KHI NẠP MỚI (Tránh lỗi PermissionError)
    try:
        vectorstore = Chroma(
            persist_directory=DB_PATH,
            embedding_function=embeddings
        )
        
        # Lấy danh sách ID hiện có để xóa sạch
        existing_data = vectorstore.get()
        if existing_data['ids']:
            vectorstore.delete(ids=existing_data['ids'])
            print(f"Đã dọn dẹp {len(existing_data['ids'])} dữ liệu cũ.")
        
        # NẠP DỮ LIỆU MỚI
        vectorstore.add_documents(documents=splits)
        print("--- HOÀN THÀNH! ---")
        return len(splits)

    except Exception as e:
        print(f"Lỗi khi ghi vào Database: {e}")
        # Nếu lỗi nặng quá, phương án cuối là xóa thư mục (nhưng dễ bị lỗi WinError 32)
        return 0