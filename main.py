import os
import chromadb
from chromadb.utils import embedding_functions
import openai

# ==========================================
# 설정 및 초기화
# ==========================================
# [중요] 실제 배포 시에는 환경 변수나 별도의 설정 파일로 관리하는 것을 권장합니다.
OPENAI_API_KEY = "sk-..."  # 본인의 OpenAI API Key 입력

# ChromaDB 클라이언트 초기화 (In-Memory)
client = chromadb.Client()

# 임베딩 모델 설정 (한국어 지원 모델)
# paraphrase-multilingual-mpnet-base-v2 모델을 사용합니다.
print("[System] Loading embedding model...")
hf_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="paraphrase-multilingual-mpnet-base-v2"
)

collection_name = "knowledge_base"
collection = client.get_or_create_collection(
    name=collection_name,
    embedding_function=hf_ef
)

# ==========================================
# 함수 정의
# ==========================================

def load_and_embed_data(folder_path):
    """
    지정된 폴더 내의 .txt 파일들을 읽어와 Vector DB에 저장합니다.
    """
    # 폴더가 존재하지 않으면 생성 및 샘플 파일 작성
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"[System] Created directory: {folder_path}")
        sample_path = os.path.join(folder_path, "sample.txt")
        with open(sample_path, "w", encoding="utf-8") as f:
            f.write("RAG(Retrieval-Augmented Generation)는 검색 기술과 거대언어모델을 결합한 기술입니다.")
        print("[System] Created sample data file.")

    documents = []
    ids = []
    files = os.listdir(folder_path)
    
    loaded_count = 0
    for filename in files:
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                    if content.strip(): # 빈 파일 제외
                        documents.append(content)
                        ids.append(filename)
                        loaded_count += 1
            except Exception as e:
                print(f"[Error] Failed to read {filename}: {e}")

    if documents:
        collection.add(documents=documents, ids=ids)
        print(f"[System] Successfully embedded {loaded_count} documents into ChromaDB.")
    else:
        print("[Warning] No valid text files found in the data directory.")


def query_rag(query_text):
    """
    질문에 대해 Vector DB를 검색하고, LLM을 통해 답변을 생성합니다.
    """
    print(f"\n[Query] {query_text}")
    
    # 1. 벡터 검색
    results = collection.query(
        query_texts=[query_text],
        n_results=1
    )
    
    if not results['documents'] or not results['documents'][0]:
        print("[Result] No relevant documents found.")
        return

    retrieved_doc = results['documents'][0][0]
    source_id = results['ids'][0][0]
    
    print(f"[Retrieval] Source: {source_id}")
    print(f"[Context] {retrieved_doc[:100]}...") # 문맥 일부 출력

    # 2. LLM 응답 생성
    if not OPENAI_API_KEY or "sk-..." in OPENAI_API_KEY:
        print("[System] OpenAI API Key not provided. Skipping LLM generation.")
        return

    prompt = f"""
    Based on the context below, answer the user's question.
    If the answer is not in the context, state that you do not know.
    
    [Context]
    {retrieved_doc}
    
    [Question]
    {query_text}
    """

    try:
        client_openai = openai.Client(api_key=OPENAI_API_KEY)
        response = client_openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ]
        )
        answer = response.choices[0].message.content
        print(f"\n[Answer]\n{answer}")
        
    except Exception as e:
        print(f"[Error] LLM generation failed: {e}")

# ==========================================
# 메인 실행
# ==========================================
if __name__ == "__main__":
    # 데이터 로드
    data_directory = "data"
    load_and_embed_data(data_directory)

    # 검색 테스트
    user_query = "RAG 기술에 대해 설명해줘"
    query_rag(user_query)