from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates

@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Student TODO: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # TODO: optionally initialize a real LangChain/LangGraph agent when dependencies exist.
        self.langchain_agent = None
        self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Student TODO: return the agent response and token accounting.

        Pseudocode:
        - If a live agent exists, call the live path.
        - Otherwise use a deterministic offline path.
        """
        if not self.force_offline and self.config.model.api_key:
            try:
                if self.langchain_agent is None:
                    self._maybe_build_langchain_agent()
                
                if self.langchain_agent is not None:
                    if thread_id not in self.sessions:
                        self.sessions[thread_id] = SessionState()
                    state = self.sessions[thread_id]
                    
                    state.messages.append({"role": "user", "content": message})
                    
                    from langchain_core.messages import HumanMessage, AIMessage
                    history = []
                    for msg in state.messages:
                        if msg["role"] == "user":
                            history.append(HumanMessage(content=msg["content"]))
                        else:
                            history.append(AIMessage(content=msg["content"]))
                            
                    response_msg = self.langchain_agent.invoke(history)
                    response = str(response_msg.content)
                    
                    resp_tokens = estimate_tokens(response)
                    state.token_usage += resp_tokens
                    
                    prompt_tokens = sum(estimate_tokens(m.content) for m in history)
                    state.prompt_tokens_processed += prompt_tokens
                    
                    state.messages.append({"role": "assistant", "content": response})
                    
                    return {
                        "response": response,
                        "tokens": resp_tokens,
                        "prompt_tokens": prompt_tokens
                    }
            except Exception:
                pass
                
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        if thread_id not in self.sessions:
            return 0
        return self.sessions[thread_id].token_usage

    def prompt_token_usage(self, thread_id: str) -> int:
        if thread_id not in self.sessions:
            return 0
        return self.sessions[thread_id].prompt_tokens_processed

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Student TODO: implement a simple offline behavior.

        Suggested behavior:
        - Store the new user message in the session
        - Generate a short deterministic reply
        - Update token counts
        - Never remember facts across different thread ids
        """
        if thread_id not in self.sessions:
            self.sessions[thread_id] = SessionState()
        
        state = self.sessions[thread_id]
        state.messages.append({"role": "user", "content": message})
        
        # Build local context of facts
        facts = {}
        for m in state.messages:
            if m["role"] == "user":
                facts.update(extract_profile_updates(m["content"]))
                
        lower_msg = message.lower()
        answers = []
        
        if "tên" in lower_msg:
            if "name" in facts:
                answers.append(f"Tên bạn là {facts['name']}.")
            else:
                answers.append("Mình chưa biết tên của bạn.")
                
        if "nghề" in lower_msg or "làm việc" in lower_msg or "công việc" in lower_msg:
            if "profession" in facts:
                answers.append(f"Bạn đang làm {facts['profession']}.")
            else:
                answers.append("Mình chưa biết nghề nghiệp của bạn.")
                
        if "đâu" in lower_msg or "nơi ở" in lower_msg or "sống" in lower_msg:
            if "location" in facts:
                answers.append(f"Bạn đang ở {facts['location']}.")
            else:
                answers.append("Mình chưa biết nơi ở của bạn.")
                
        if "đồ uống" in lower_msg or "thích uống" in lower_msg or "uống" in lower_msg:
            if "drink" in facts:
                answers.append(f"Đồ uống yêu thích của bạn là {facts['drink']}.")
                
        if "món ăn" in lower_msg or "thích ăn" in lower_msg or "ăn" in lower_msg:
            if "food" in facts:
                answers.append(f"Món ăn yêu thích của bạn là {facts['food']}.")
                
        if "con" in lower_msg or "nuôi" in lower_msg:
            if "pet" in facts:
                answers.append(f"Bạn nuôi một bé {facts['pet']}.")
                
        if "style" in lower_msg or "phong cách" in lower_msg or "trả lời" in lower_msg:
            if "style" in facts:
                answers.append(f"Style trả lời bạn thích là {facts['style']}.")

        if answers:
            response = " ".join(answers)
        else:
            response = f"Mình ghi nhận thông điệp: '{message}'."
            
        resp_tokens = estimate_tokens(response)
        state.token_usage += resp_tokens
        
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in state.messages)
        state.prompt_tokens_processed += prompt_tokens
        
        state.messages.append({"role": "assistant", "content": response})
        
        return {
            "response": response,
            "tokens": resp_tokens,
            "prompt_tokens": prompt_tokens
        }

    def _maybe_build_langchain_agent(self):
        """Student TODO: optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """
        if self.force_offline or not self.config.model.api_key:
            self.langchain_agent = None
            return
        
        try:
            self.langchain_agent = build_chat_model(self.config.model)
        except Exception:
            self.langchain_agent = None
