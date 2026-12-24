import re
from dataclasses import dataclass

from . import gemini
from .config import get_settings
from .prompts import system_prompt, user_message

AI_PROJECTS = ("project_youtube_rag_overview", "project_nova_overview")
WEB_PROJECTS = ("project_scibble", "project_muse")


# Stable KB IDs determine display order independently of vector similarity.
LATEST = WEB_PROJECTS + ("project_nova_overview", "project_youtube_rag_overview")
FEATURED = LATEST + ("project_saisa_overview",)
NUMBER_WORDS = "zero one two three four five six seven eight nine ten".split()
NAMED = re.compile(r"\b(youtube|nova|portfolio agent|scibble|muse|saisa|ghumo|csv|"
                   r"taskflow|desktop automation|build this|mentora|agritask)\b")
SPECIFIC = re.compile(
    r"\b(academic|college|major|minor|older|other|more projects|else|remaining|"
    r"deployed|live|prototype|local|production|team|collaboration|travel|tourism|"
    r"attendance|visuali[sz]ation|data|automation|learning platform|open source|"
    r"uses?|used|using|technologies|tech stack|database|docker|python|javascript|"
    r"typescript|react|socket io|mongodb|supabase|challenges?|architecture|"
    r"metrics?|users?|work experience|how many|why|compare|difference|who built|"
    r"except|excluding|without|only names|names only|links?|github|salary|education|internships?)\b"
)


@dataclass(frozen=True)
class Selection:
    ids: tuple[str, ...] = ()
    curated: bool = False


def select_projects(question: str, history: list[dict]) -> Selection:
    q = re.sub(r"[^a-z0-9]+", " ", question.lower().replace("é", "e")).strip()
    q = re.sub(r"^(?:(?:hey|hello|hi) )?nova ", "", q)
    # Pin the evidence for download links and project-specific measurements.
    if re.search(r"\b(resume|cv|curriculum vitae)\b", q) and not re.search(
        r"\b(resume chat|resume the|resume live|resume game)\b", q
    ):
        return Selection(("faq_resume", "resume_status"))
    if re.search(r"\b(mrr|mean reciprocal rank)\b", q):
        if "youtube" in q or "you tube" in q:
            return Selection(("project_youtube_rag_data_eval",))
        return Selection(("project_nova_safeguards_eval",))
    if re.search(r"\bprojects\b", q) and re.search(r"\b(deployed|live|hosted)\b", q) and not NAMED.search(q):
        return Selection(("faq_deployed",))
    if NAMED.search(q):
        return Selection()
    if re.search(r"\bdocker\b", q) and not re.search(r"\bprojects?\b", q):
        return Selection(("skills_frameworks_tools",))
    ai = re.search(r"\b(ai|ml|aiml|genai|rag|llms?|machine learning|artificial intelligence)\b", q)
    web = re.search(r"\b(full ?stack|web(?:site|dev)?s?|front ?end|back ?end)\b", q)
    projects = re.search(
        r"\b(projects?|built|apps?|applications?|showcase|work samples|"
        r"(?:best|latest|recent|strongest|featured|notable) work|worked on|"
        r"(?:walk|talk) (?:me|us) through (?:his |your )?portfolio)\b", q
    )
    if ai or web:
        if not projects and (len(q.split()) > 6 or re.search(
            r"\b(education|degree|internships?|jobs?|roles?|availability|certifications?|models?|database|agents?)\b", q
        )):
            return Selection()
        return Selection((AI_PROJECTS if ai else ()) + (WEB_PROJECTS if web else ()))
    if not projects or SPECIFIC.search(q):
        return Selection()
    if history and re.search(r"\b(those|these|that area|that field)\b", q):
        previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        return select_projects(previous, [])
    # Interpret counts close to the project noun, not "in five sentences".
    count = re.search(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b"
        r"(?: of)?(?: (?:his|your|the|best|latest|main|recent|strongest|top|most|impressive))*"
        r" (?:projects?|apps?|applications?)\b", q
    )
    if count:
        token = count[1]
        n = int(token) if token.isdigit() else NUMBER_WORDS.index(token)
        if 1 <= n <= len(FEATURED):
            return Selection(FEATURED[:n], curated=True)
    if count or re.search(r"\b(all|every|complete|entire)\b", q):
        return Selection(LATEST + ("projects_overview",))
    if re.search(r"\b(project|app|application)\b", q):
        return Selection()  # Let a singular question use its own context.
    return Selection(LATEST, curated=True)


def featured_passages(collection, ids):
    rows = collection.get(ids=list(ids), include=["documents", "metadatas"])
    by_id = {
        meta["id"]: {"id": meta["id"], "title": meta["title"], "text": doc,
                     "distance": None, "metadata": meta}
        for doc, meta in zip(rows["documents"], rows["metadatas"])
    }
    return [by_id[key] for key in ids if key in by_id]


def _retrieval_query(question: str, history: list[dict]) -> str:
    """Short follow-ups ("what about SAISA?") borrow the previous user turn."""
    if history and len(question.split()) < 8:
        previous = [m["content"] for m in history if m["role"] == "user"]
        if previous:
            return f"{previous[-1]} {question}"
    return question


def retrieve(collection, question: str, history: list[dict], k: int | None = None,
             *, selection: Selection | None = None) -> list[dict]:
    k = k or get_settings().top_k
    selection = selection or select_projects(question, history)
    ids = selection.ids[:k]
    featured = featured_passages(collection, ids) if ids else []
    if len(featured) == k or (selection.curated and len(featured) == len(ids)):
        return featured
    query = question if ids else _retrieval_query(question, history)
    vector = gemini.embed([query], "RETRIEVAL_QUERY")[0]
    res = collection.query(
        query_embeddings=[vector],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    matches = [
        {
            "id": meta["id"],
            "title": meta["title"],
            "text": doc,
            "distance": dist,
            "metadata": meta,
        }
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
        if meta["id"] not in ids
    ]
    return (featured + matches)[:k]


def _clean_history(history: list[dict]) -> list[dict]:
    history = history[-get_settings().max_history_messages :]
    while history and history[0]["role"] != "user":  # Gemini expects a user turn first
        history = history[1:]
    return history


@dataclass
class AnswerPlan:
    sources: list[dict]
    paragraphs: tuple[str, ...] = ()
    generation_args: tuple = ()


def prepare_answer(collection, question: str, history: list[dict]) -> AnswerPlan:
    history = _clean_history(history)
    selection = select_projects(question, history)
    # Explicit lists have their own size, independent of the vector search limit.
    k = len(selection.ids) if selection.curated else None
    passages = retrieve(collection, question, history, k, selection=selection)
    sources = [{"id": p["id"], "title": p["title"]} for p in passages]
    if (selection.curated and tuple(p["id"] for p in passages) == selection.ids
            and all(p["metadata"].get("summary") for p in passages)):
        lines = tuple(f"{i}. {p['metadata']['summary']}" for i, p in enumerate(passages, 1))
        return AnswerPlan(sources, paragraphs=lines)
    args = (system_prompt(), history, user_message(question, passages))
    return AnswerPlan(sources, generation_args=args)


EMPTY_ANSWER = "Sorry, I couldn't generate an answer. Please try again."
