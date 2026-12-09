"""Retrieval-augmented generation: RRF search plus an LLM answer."""

from .hybrid_search import HybridSearch
from .llm import complete_user_prompt, get_llm_client
from .search_utils import load_movies

RAG_PROMPT = """You are a RAG agent for Webflyx, a movie streaming service.
Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.
Provide a comprehensive answer that addresses the user's query.

Query: {query}

Documents:
{docs}

Answer:"""


def retrieve_and_generate(query: str, limit: int = 5) -> tuple[list[dict], str]:
    """RRF-search movies, then have the LLM answer from the results."""
    search = HybridSearch(load_movies())
    results = search.rrf_search(query, 60, limit)[:limit]
    docs = "\n".join(
        f"{i}. {doc['title']} - {doc['document']}"
        for i, doc in enumerate(results, start=1)
    )
    answer = complete_user_prompt(
        get_llm_client(), RAG_PROMPT.format(query=query, docs=docs)
    ).strip()
    return results, answer


SUMMARIZE_PROMPT = """Provide information useful to the query below by synthesizing data from multiple search results in detail.

The goal is to provide comprehensive information so that users know what their options are.
Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.

This should be tailored to Webflyx users. Webflyx is a movie streaming service.

Query: {query}

Search results:
{results}

Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:"""


def summarize_results(query: str, limit: int = 5) -> tuple[list[dict], str]:
    """RRF-search movies, then have the LLM summarize the results."""
    search = HybridSearch(load_movies())
    results = search.rrf_search(query, 60, limit)[:limit]
    docs = "\n".join(
        f"{i}. {doc['title']} - {doc['document']}"
        for i, doc in enumerate(results, start=1)
    )
    summary = complete_user_prompt(
        get_llm_client(), SUMMARIZE_PROMPT.format(query=query, results=docs)
    ).strip()
    return results, summary


CITATIONS_PROMPT = """Answer the query below and give information based on the provided documents.

The answer should be tailored to users of Webflyx, a movie streaming service.
If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

Query: {query}

Documents:
{documents}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources in the format [1], [2], etc. when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the provided documents, say "I don't have enough information"
- Be direct and informative

Answer:"""


def answer_with_citations(query: str, limit: int = 5) -> tuple[list[dict], str]:
    """RRF-search movies, then have the LLM answer with [n] citations."""
    search = HybridSearch(load_movies())
    results = search.rrf_search(query, 60, limit)[:limit]
    docs = "\n".join(
        f"{i}. {doc['title']} - {doc['document']}"
        for i, doc in enumerate(results, start=1)
    )
    answer = complete_user_prompt(
        get_llm_client(), CITATIONS_PROMPT.format(query=query, documents=docs)
    ).strip()
    return results, answer


QUESTION_PROMPT = """Answer the user's question based on the provided movies that are available on Webflyx, a streaming service.

Question: {question}

Documents:
{context}

Instructions:
- Answer questions directly and concisely
- Prefer information from the documents
- You may also use your own knowledge of movies to fill in gaps
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""


def answer_question(question: str, limit: int = 5) -> tuple[list[dict], str]:
    """RRF-search movies, then have the LLM answer the question casually."""
    search = HybridSearch(load_movies())
    results = search.rrf_search(question, 60, limit)[:limit]
    context = "\n".join(
        f"{i}. {doc['title']} - {doc['document']}"
        for i, doc in enumerate(results, start=1)
    )
    answer = complete_user_prompt(
        get_llm_client(), QUESTION_PROMPT.format(question=question, context=context)
    ).strip()
    return results, answer
