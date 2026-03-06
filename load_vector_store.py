from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()


video_id = 'Gfr50f6ZBvo'
embedding = OpenAIEmbeddings(model='text-embedding-3-small')
ytt_api = YouTubeTranscriptApi()

try:
    transcript_list = ytt_api.fetch(video_id=video_id)

    transcript = " ".join(chunk.text for chunk in transcript_list)
except TranscriptsDisabled:
    print('transcript not available')

splitter = RecursiveCharacterTextSplitter(chunk_size = 1500,chunk_overlap = 200)
chunks = splitter.create_documents([transcript])

vector_store = FAISS.from_documents(documents=chunks,embedding=embedding)

vector_store.save_local('faiss_yt_store_index')