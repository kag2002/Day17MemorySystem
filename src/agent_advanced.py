from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Student TODO: implement Agent B / Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # TODO: optionally initialize a real LangChain/LangGraph agent.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Student TODO: route between offline mode and live mode."""
        if not self.force_offline and self.config.model.api_key:
            try:
                if self.langchain_agent is None:
                    self._maybe_build_langchain_agent()
                
                if self.langchain_agent is not None:
                    # 1. Extract and update profile facts from user message
                    updates = extract_profile_updates(message)
                    self.profile_store.upsert_facts(user_id, updates)
                    
                    # 2. Append incoming message to compact memory
                    self.compact_memory.append(thread_id, "user", message)
                    
                    # 3. Estimate prompt context tokens
                    prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
                    
                    # 4. Generate response using LLM with injected history & profile
                    profile = self.profile_store.read_text(user_id)
                    mem_ctx = self.compact_memory.context(thread_id)
                    summary = mem_ctx.get("summary", "")
                    recent_messages = mem_ctx.get("messages", [])
                    
                    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
                    
                    sys_prompt = f"You are a helpful AI assistant with memory systems.\n\n[User Profile]\n{profile}\n\n[History Summary]\n{summary}"
                    
                    messages_to_send = [SystemMessage(content=sys_prompt)]
                    for m in recent_messages[:-1]:
                        if m["role"] == "user":
                            messages_to_send.append(HumanMessage(content=m["content"]))
                        else:
                            messages_to_send.append(AIMessage(content=m["content"]))
                    messages_to_send.append(HumanMessage(content=message))
                    
                    response_msg = self.langchain_agent.invoke(messages_to_send)
                    response = str(response_msg.content)
                    
                    # 5. Append assistant reply to compact memory
                    self.compact_memory.append(thread_id, "assistant", response)
                    
                    resp_tokens = estimate_tokens(response)
                    
                    self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + resp_tokens
                    self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
                    
                    return {
                        "response": response,
                        "tokens": resp_tokens,
                        "prompt_tokens": prompt_tokens
                    }
            except Exception:
                pass
                
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Student TODO: implement the deterministic advanced path.

        Pseudocode:
        1. Extract stable profile facts from the incoming message.
        2. Persist those facts into `User.md`.
        3. Append the message into compact memory.
        4. Estimate prompt-context load from `User.md` + summary + recent messages.
        5. Generate a response that can answer long-term recall questions.
        6. Append the assistant reply and update token counters.
        """
        # 1. Extract updates
        updates = extract_profile_updates(message)
        
        # 2. Persist facts
        self.profile_store.upsert_facts(user_id, updates)
        
        # 3. Append message to compact memory
        self.compact_memory.append(thread_id, "user", message)
        
        # 4. Estimate prompt context
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        
        # 5. Generate deterministic answer
        response = self._offline_response(user_id, thread_id, message)
        
        # 6. Append assistant reply to compact memory
        self.compact_memory.append(thread_id, "assistant", response)
        resp_tokens = estimate_tokens(response)
        
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + resp_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        
        return {
            "response": response,
            "tokens": resp_tokens,
            "prompt_tokens": prompt_tokens
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Student TODO: estimate the context carried into one turn.

        Hint:
        - Include `User.md`
        - Include compact summary text
        - Include recent kept messages
        """
        profile_text = self.profile_store.read_text(user_id)
        mem_ctx = self.compact_memory.context(thread_id)
        summary_text = str(mem_ctx.get("summary", ""))
        messages = mem_ctx.get("messages", [])
        
        tokens = estimate_tokens(profile_text) + estimate_tokens(summary_text)
        tokens += sum(estimate_tokens(m["content"]) for m in messages)
        return tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Student TODO: return a deterministic answer using persisted memory.

        Make sure the advanced agent can answer questions like:
        - "Mình tên gì?"
        - "Hiện tại mình làm nghề gì?"
        - "Nhắc lại style trả lời mình thích"
        - questions in the long stress dataset
        """
        facts = self.profile_store.read_facts(user_id)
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
            return " ".join(answers)
        else:
            return f"Mình ghi nhận thông điệp của bạn: '{message}'."

    def _maybe_build_langchain_agent(self):
        """Student TODO: wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """
        if self.force_offline or not self.config.model.api_key:
            self.langchain_agent = None
            return
        
        try:
            self.langchain_agent = build_chat_model(self.config.model)
        except Exception:
            self.langchain_agent = None
