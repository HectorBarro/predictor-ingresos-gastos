from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from .prompts import ANALYSIS_PROMPT, SYSTEM_PROMPT


def build_analysis_chain(llm):
    """Return a minimal LangChain runnable for customer analysis."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", ANALYSIS_PROMPT),
        ]
    )
    return prompt | llm
