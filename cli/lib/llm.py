"""LLM access via OpenRouter for query enhancement and re-ranking."""

import os

from dotenv import load_dotenv
from openai import OpenAI


def get_llm_client() -> OpenAI:
    """Create an OpenAI client pointed at OpenRouter."""
    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        timeout=120.0,
    )


def complete_user_prompt(client: OpenAI, prompt: str) -> str:
    """Send one user message and return the model's text reply."""
    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or ""


SPELL_PROMPT = """Fix any spelling errors in the user-provided movie search query below.
Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
Preserve punctuation and capitalization unless a change is required for a typo fix.
If there are no spelling errors, or if you're unsure, output the original query unchanged.
Output only the final query text, nothing else.
User query: "{query}"
"""


def correct_spelling(client: OpenAI, query: str) -> str:
    """Return the query with high-confidence typos fixed."""
    return complete_user_prompt(client, SPELL_PROMPT.format(query=query)).strip()


REWRITE_PROMPT = """Rewrite the user-provided movie search query below to be more specific and searchable.

Consider:
- Common movie knowledge (famous actors, popular films)
- Genre conventions (horror = scary, animation = cartoon)
- Keep the rewritten query concise (under 10 words)
- It should be a Google-style search query, specific enough to yield relevant results
- Don't use boolean logic

Examples:
- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
- "movie about bear in london with marmalade" -> "Paddington London marmalade"
- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

If you cannot improve the query, output the original unchanged.
Output only the rewritten query text, nothing else.

User query: "{query}"
"""


def rewrite_query(client: OpenAI, query: str) -> str:
    """Rewrite a vague query into a specific, searchable one."""
    return complete_user_prompt(client, REWRITE_PROMPT.format(query=query)).strip()
