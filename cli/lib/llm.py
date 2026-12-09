"""LLM access for query enhancement and re-ranking.

Primary backend is the OpenCode Go subscription (fast, generous limits);
falls back to OpenRouter's free router when no Go key is configured.
"""

import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

GLOBAL_KEYS_PATH = Path.home() / ".config" / "api-keys.env"

GO_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
GO_MODEL = "muse-spark-1.3-contributor"
GO_SESSION = "rag-search-engine"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "openrouter/free"


def get_llm_client() -> OpenAI:
    """Create an LLM client, preferring OpenCode Go over OpenRouter."""
    load_dotenv()
    if GLOBAL_KEYS_PATH.exists():
        load_dotenv(GLOBAL_KEYS_PATH)
    go_key = os.environ.get("OPENCODE_GO_API_KEY")
    if go_key:
        return OpenAI(
            base_url=GO_BASE_URL,
            api_key=go_key,
            timeout=120.0,
            default_headers={"x-opencode-session": GO_SESSION},
        )
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        timeout=120.0,
    )


def _is_go_backend(client: OpenAI) -> bool:
    return "opencode.ai" in str(client.base_url)


def _chat_model(client: OpenAI) -> str:
    return GO_MODEL if _is_go_backend(client) else OPENROUTER_MODEL


def _responses_text(response: object) -> str:
    """Extract concatenated output_text from a Responses API result."""
    chunks: list[str] = []
    output = getattr(response, "output", None) or []
    for item in output:
        if getattr(item, "type", None) == "message":
            for content in getattr(item, "content", None) or []:
                if getattr(content, "type", None) == "output_text":
                    chunks.append(getattr(content, "text", ""))
    return "".join(chunks)


def complete_user_prompt(client: OpenAI, prompt: str) -> str:
    """Send one user prompt and return the model's text reply."""
    if _is_go_backend(client):
        response = client.responses.create(
            model=_chat_model(client),
            input=prompt,
        )
        return _responses_text(response) or ""
    response = client.chat.completions.create(
        model=_chat_model(client),
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or ""


def describe_image(client: OpenAI, image_path: str, query: str) -> tuple[str, int]:
    """Ask the model to rewrite `query` using the image; return text + tokens."""
    import base64
    import mimetypes

    from openai.types.chat import ChatCompletionMessageParam

    mime, _ = mimetypes.guess_type(image_path)
    mime = mime or "image/jpeg"
    with open(image_path, "rb") as f:
        img = f.read()
    data_url = f"data:{mime};base64,{base64.b64encode(img).decode()}"
    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": DESCRIBE_IMAGE_PROMPT.strip()},
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": query.strip()},
            ],
        }
    ]
    response = client.chat.completions.create(
        model=_chat_model(client),
        messages=messages,
    )
    content = response.choices[0].message.content
    if content is None:
        raise RuntimeError("No text in API response")
    total = response.usage.total_tokens if response.usage is not None else 0
    return content.strip(), total


DESCRIBE_IMAGE_PROMPT = """Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
- Synthesize visual and textual information
- Focus on movie-specific details (actors, scenes, style, etc.)
- Return only the rewritten query, without any additional commentary"""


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


def complete_system_prompt(client: OpenAI, prompt: str) -> str:
    """Send one system prompt (used for re-ranking) and return the reply."""
    if _is_go_backend(client):
        response = client.responses.create(
            model=_chat_model(client),
            input=prompt,
        )
        return _responses_text(response) or ""
    response = client.chat.completions.create(
        model=_chat_model(client),
        messages=[{"role": "system", "content": prompt}],
    )
    return response.choices[0].message.content or ""


RERANK_PROMPT = """Rate how well this movie matches the search query.

Query: "{query}"
Movie: {title} - {document}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Output ONLY the number in your response, no other text or explanation.

Score:"""


def score_document(client: OpenAI, query: str, doc: dict, retries: int = 3) -> float:
    """Ask the LLM for a 0-10 relevance score, retrying malformed replies."""
    prompt = RERANK_PROMPT.format(
        query=query, title=doc.get("title", ""), document=doc.get("document", "")
    )
    for _ in range(retries):
        try:
            return float(complete_system_prompt(client, prompt).strip())
        except (ValueError, TypeError):
            continue
    return 0.0


def rerank_individual(
    client: OpenAI, query: str, docs: list[dict]
) -> list[tuple[dict, float]]:
    """Score each document with the LLM; return (doc, score) sorted desc."""
    scored: list[tuple[dict, float]] = []
    for i, doc in enumerate(docs, start=1):
        print(f"Scoring document {i}/{len(docs)}...", file=sys.stderr)
        scored.append((doc, score_document(client, query, doc)))
        time.sleep(3)
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


BATCH_RERANK_PROMPT = """Rank the movies listed below by relevance to the following search query.

Query: "{query}"

Movies:
{doc_list}

Return the movie IDs in order of relevance, best match first.

Your response must be a raw JSON array of integers.
Do not wrap the JSON in Markdown. Do not use a ```json code block.
Do not include any explanatory text.

For example:
[75, 12, 34, 2, 1]

Ranking:"""


def _parse_ranking(reply: str) -> list[int]:
    """Extract a JSON array of ints from a reply, tolerating fences."""
    text = reply.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        ).strip()
    try:
        ids = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end <= start:
            raise ValueError(f"no JSON array in reply: {reply[:80]!r}")
        ids = json.loads(text[start : end + 1])
    return [int(i) for i in ids]


def rerank_batch(
    client: OpenAI, query: str, docs: list[dict], retries: int = 3
) -> list[dict]:
    """Rank all documents in one LLM call; return docs best-first."""
    doc_list = "\n".join(
        f"{doc['id']}: {doc['title']} - {doc.get('document', '')}" for doc in docs
    )
    prompt = BATCH_RERANK_PROMPT.format(query=query, doc_list=doc_list)
    by_id = {doc["id"]: doc for doc in docs}
    ranked_ids: list[int] = []
    for _ in range(retries):
        try:
            ranked_ids = _parse_ranking(complete_system_prompt(client, prompt))
            break
        except (ValueError, TypeError):
            continue
    ordered = [by_id[i] for i in ranked_ids if i in by_id]
    seen = set(ranked_ids)
    ordered.extend(doc for doc in docs if doc["id"] not in seen)
    return ordered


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


JUDGE_PROMPT = """Rate how relevant each result is to this query on a 0-3 scale:

Query: "{query}"

Results:
{results}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers other than 0, 1, 2, or 3.

Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

[2, 0, 3, 2, 0, 1]"""


def judge_results(
    client: OpenAI, query: str, docs: list[dict], retries: int = 3
) -> list[int]:
    """Score displayed results 0-3 with the LLM judge, best effort."""
    formatted = "\n".join(
        f"{i}. {doc['title']} - {doc.get('document', '')}"
        for i, doc in enumerate(docs, start=1)
    )
    prompt = JUDGE_PROMPT.format(query=query, results=formatted)
    for _ in range(retries):
        try:
            ids = _parse_ranking(complete_system_prompt(client, prompt))
            if len(ids) == len(docs) and all(0 <= s <= 3 for s in ids):
                return ids
        except (ValueError, TypeError):
            continue
    return [0] * len(docs)


def rewrite_query(client: OpenAI, query: str) -> str:
    """Rewrite a vague query into a specific, searchable one."""
    return complete_user_prompt(client, REWRITE_PROMPT.format(query=query)).strip()


EXPAND_PROMPT = """Expand the user-provided movie search query below with related terms.

Add synonyms and related concepts that might appear in movie descriptions.
Keep expansions relevant and focused.
Output only the additional terms; they will be appended to the original query.

Examples:
- "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
- "action movie with bear" -> "action thriller bear chase fight adventure"
- "comedy with bear" -> "comedy funny bear humor lighthearted"

User query: "{query}"
"""


def expand_query(client: OpenAI, query: str) -> str:
    """Return additional related terms to append to the query."""
    return complete_user_prompt(client, EXPAND_PROMPT.format(query=query)).strip()
