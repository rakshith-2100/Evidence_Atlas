"""Planner (architecture section 2): topic + audience -> 3-6 sub-questions, each
with the fields an answer needs and short search queries for paper search."""
from __future__ import annotations

import re

from typing import Literal

from pydantic import BaseModel, Field

from app.llm import LLM
from app.schemas import Record, SubQuestion
from app.prompts import load_prompt

SYSTEM = load_prompt("planner")
REFINE_SYSTEM = load_prompt("refine_queries")
MAX_KEY_PAPERS = 8
MAX_REFINE_QUERIES = 6


class PlannedQuestion(BaseModel):
    text: str
    needed_fields: list[str] = []
    search_queries: list[str] = Field(min_length=1)


class PlanResult(BaseModel):
    sub_questions: list[PlannedQuestion] = Field(min_length=3, max_length=6)
    topic_queries: list[str] = Field(min_length=1)
    key_papers: list[str] = []  # titles of central papers, looked up by title


class Query(Record):
    query_id: str  # "q01"; "t01" for a title lookup; "r01" for a second-round query
    question_id: str | None  # None for topic-wide queries
    text: str
    kind: Literal["keywords", "title"] = "keywords"


class Plan(Record):
    topic: str
    audience: str
    sub_questions: list[SubQuestion]
    queries: list[Query]


def clean_query(text: str) -> str:
    text = re.sub(r"\b(AND|OR|NOT)\b", " ", text)
    text = re.sub(r"[\"'()\[\]]", " ", text)
    return " ".join(text.split())


def to_plan(topic: str, audience: str, result: PlanResult) -> Plan:
    questions, queries, seen = [], [], set()

    def add(text: str, qid: str | None) -> None:
        t = clean_query(text)
        if t and t.lower() not in seen:
            seen.add(t.lower())
            queries.append(Query(query_id=f"q{len(queries) + 1:02d}", question_id=qid, text=t))

    for t in result.topic_queries:
        add(t, None)
    for i, pq in enumerate(result.sub_questions, start=1):
        qid = f"Q{i}"
        questions.append(SubQuestion(question_id=qid, text=pq.text.strip(), needed_fields=pq.needed_fields))
        for t in pq.search_queries[:3]:
            add(t, qid)
    titles = 0
    for t in result.key_papers[:MAX_KEY_PAPERS]:
        t = " ".join(re.sub(r"[\"'()\[\]]", " ", t).split())
        if t and f"title:{t.lower()}" not in seen:
            seen.add(f"title:{t.lower()}")
            titles += 1
            queries.append(Query(query_id=f"t{titles:02d}", question_id=None, text=t, kind="title"))
    return Plan(topic=topic, audience=audience, sub_questions=questions, queries=queries)


class RefineResult(BaseModel):
    queries: list[str] = []


def refine_queries(llm: LLM, plan: Plan, top_papers: list[tuple[str, str]]) -> list[Query]:
    """Second round: new keyword queries from the terms the best kept papers use.
    top_papers: (title, start of abstract). Returns only queries not already asked."""
    asked = {q.text.lower() for q in plan.queries}
    papers = "\n".join(f"- {t}: {a[:300]}" for t, a in top_papers)
    prompt = (f"Topic: {plan.topic}\nSub-questions:\n" + "\n".join(f"{q.question_id}: {q.text}" for q in plan.sub_questions)
              + "\n\nQueries already searched:\n" + "\n".join(f"- {q.text}" for q in plan.queries if q.kind == "keywords")
              + f"\n\nThe most relevant papers found so far:\n{papers}\n\nGive the new queries.")
    result = llm.call_json("agent", REFINE_SYSTEM, prompt, RefineResult, step="refine_queries", max_tokens=800)
    out: list[Query] = []
    for t in result.queries:
        t = clean_query(t)
        if t and t.lower() not in asked and len(out) < MAX_REFINE_QUERIES:
            asked.add(t.lower())
            out.append(Query(query_id=f"r{len(out) + 1:02d}", question_id=None, text=t))
    return out


def plan_topic(llm: LLM, topic: str, audience: str) -> Plan:
    result = llm.call_json("agent", SYSTEM.format(audience=audience), f"Topic: {topic}\n\nMake the plan.",
                           PlanResult, step="plan", max_tokens=2_000)
    return to_plan(topic, audience, result)
