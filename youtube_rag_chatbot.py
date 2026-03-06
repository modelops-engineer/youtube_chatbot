from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from dotenv import load_dotenv


load_dotenv()

model = ChatOpenAI(model='gpt-4o-mini', temperature=0.2)
embedding = OpenAIEmbeddings(model='text-embedding-3-small')

parser = StrOutputParser()

vector_store = FAISS.load_local(
    'faiss_yt_store_index',
    embedding,
    allow_dangerous_deserialization=True
    )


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


def get_context_doc(context_doc):
    context_text = "\n\n".join(doc.page_content for doc in context_doc)

    return context_text


question = "Who is the speaker?"

parallel_chain = RunnableParallel({
    'context' : retriever | RunnableLambda(get_context_doc),
    'question' : RunnablePassthrough()
})



main_chain = parallel_chain | prompt | model | parser

result = main_chain.invoke(question)

print(result)