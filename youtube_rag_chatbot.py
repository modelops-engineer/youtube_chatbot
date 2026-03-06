from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import TranscriptsDisabled,YouTubeTranscriptApi
from typing import Literal,Optional
from pydantic import Field
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv


load_dotenv()

model = ChatOpenAI(model='gpt-4o-mini', temperature=0.2)

parser = StrOutputParser()

video_id ="Gfr50f6ZBvo"

try:
    ytt_api = YouTubeTranscriptApi()
    transcript_list = ytt_api.fetch(video_id=video_id, languages=['en'])

    # flatten the script
    transcript = " ".join(chunk.text for chunk in transcript_list)
except TranscriptsDisabled:
    print('No transcript available')


splitter = RecursiveCharacterTextSplitter(chunk_size = 1000,chunk_overlap = 200)
chunks = splitter.create_documents([transcript])


embeddings = OpenAIEmbeddings(model='text-embedding-3-small')
vector_store = FAISS.from_documents(chunks, embeddings)


retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k':4})

prompt = PromptTemplate(
    template='''
                You are a helpful assistant which can provide best answer to the query from the given context.
                Answer only from the context provided. If the context is insufficient and you don't know the answer give response as I don't know. \n

                {context} \n \n
                Question : {question}
''',
input_variables=['context','question']
)

question = "Who is the speaker?"
context_docs = retriever.invoke(question)

context_window = "\n\n".join(doc.page_content for doc in context_docs)

chain = prompt | model | parser

result = chain.invoke({'context':context_window, 'question': question})

print(result)