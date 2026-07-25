import os

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from core.vector_store import build_vector_store, get_retriever


def get_llm():
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0,
    )


def format_docs(docs):
    context = "\n\n".join(doc.page_content for doc in docs)

    print("=" * 80)
    print("CONTEXT SENT TO MISTRAL")
    print(context)
    print("=" * 80)

    return context


def build_rag_chain(transcript: str):

    print("=" * 60)
    print("Creating NEW RAG chain")
    print("Transcript length:", len(transcript))
    print(transcript[:300])
    print("=" * 60)

    vector_store = build_vector_store(transcript)

    retriever = get_retriever(vector_store, k=4)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are an AI assistant answering questions about a transcript.

Use ONLY the transcript provided below.

If the answer exists anywhere in the transcript,
answer it clearly and concisely.

If the answer does not exist in the transcript, reply exactly:

I could not find this information in the meeting transcript.

Do NOT use outside knowledge.
Do NOT invent information.

Transcript:
{context}
""",
            ),
            ("human", "{question}"),
        ]
    )

    llm = get_llm()

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def ask_question(rag_chain, question: str):

    print("=" * 80)
    print("QUESTION:", question)

    answer = rag_chain.invoke(question)

    print("ANSWER:")
    print(answer)
    print("=" * 80)

    return answer