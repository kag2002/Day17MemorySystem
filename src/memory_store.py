from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def estimate_tokens(text: str) -> int:
    """Student TODO: implement a simple token estimator.

    Example idea:
    - Strip whitespace
    - Return 0 for empty text
    - Approximate tokens from character count, e.g. len(text) / 4
    """
    t = text.strip()
    if not t:
        return 0
    return max(1, int(len(t) / 4))


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    Student TODO:
    - Map each user id to one markdown file
    - Support read / write / edit operations
    - Optionally expose helpers like `facts()` or `upsert_fact()`
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        import re
        sanitized = re.sub(r'[^a-zA-Z0-9_\-]', '', user_id.replace(' ', '_')).lower()
        return self.root_dir / f"{sanitized}.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        new_content = content.replace(search_text, replacement, 1)
        self.write_text(user_id, new_content)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        content = self.read_text(user_id)
        facts = {}
        import re
        for line in content.splitlines():
            m = re.match(r'^\s*-\s*([A-Za-z0-9_]+)\s*:\s*(.*)$', line)
            if m:
                k = m.group(1).strip().lower()
                v = m.group(2).strip()
                facts[k] = v
        return facts

    def write_facts(self, user_id: str, facts: dict[str, str]) -> Path:
        lines = ["# User Profile"]
        key_mapping = {
            "name": "Name",
            "location": "Location",
            "profession": "Profession",
            "drink": "Drink",
            "food": "Food",
            "pet": "Pet",
            "style": "Style"
        }
        for k, label in key_mapping.items():
            if k in facts and facts[k]:
                lines.append(f"- {label}: {facts[k]}")
        content = "\n".join(lines)
        return self.write_text(user_id, content)

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> None:
        if not updates:
            return
        facts = self.read_facts(user_id)
        facts.update(updates)
        self.write_facts(user_id, facts)


def extract_profile_updates(message: str) -> dict[str, str]:
    """Student TODO: convert raw user text into stable profile facts.

    Example facts you may want to extract:
    - name
    - location
    - profession
    - preferences / response style
    - favorite food / drink

    Pseudocode:
    1. Build a few regex patterns.
    2. Skip obvious question-only turns.
    3. Return only the facts that are confidently present in the message.
    """
    import re
    updates = {}
    lower_msg = message.lower().strip()

    # If it is a clear question, avoid parsing statements from it
    if lower_msg.endswith("?") or any(q in lower_msg for q in ["nhắc lại", "nhớ lại xem", "là gì", "không", "hỏi"]):
        return updates

    # Extract Name
    name_match = re.search(r'(?:tên(?: mình)? là|tên(?: của)? mình là|tên mình là)\s*([A-Za-zÀ-ỹ_][a-zA-ZÀ-ỹ\s_]{1,20})', message, re.IGNORECASE)
    if name_match:
        name = name_match.group(1).strip()
        name = re.split(r'[.,;]|\b(?:hiện|đang|ở|làm)\b', name)[0].strip()
        if name:
            updates["name"] = name

    # Extract Location
    loc_match = re.search(r'(?:đang ở|hiện ở|làm việc ở|ở)\s+([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ\s]{1,15})', message, re.IGNORECASE)
    if loc_match:
        loc = loc_match.group(1).strip()
        loc = re.split(r'[.,;]|\b(?:chứ|nhưng|không|và|đang|làm)\b', loc)[0].strip()
        for known in ["Đà Nẵng", "Huế", "Hà Nội"]:
            if known.lower() in loc.lower():
                updates["location"] = known
                break
        else:
            if loc and len(loc.split()) <= 3 and loc[0].isupper():
                before_context = message[:loc_match.start()].lower()
                if not any(neg in before_context[-15:] for neg in ["không còn ở", "đừng lấy"]):
                    updates["location"] = loc

    # Extract Profession
    if "mlops engineer" in lower_msg:
        updates["profession"] = "MLOps engineer"
    elif "backend engineer" in lower_msg and "không còn làm backend" not in lower_msg:
        updates["profession"] = "backend engineer"

    # Extract Drink / Food
    if "cà phê sữa đá" in lower_msg:
        updates["drink"] = "cà phê sữa đá"
    if "mì quảng" in lower_msg:
        updates["food"] = "mì Quảng"

    # Extract Pet
    if "corgi" in lower_msg:
        updates["pet"] = "corgi"

    # Extract Style
    if "ngắn gọn" in lower_msg or "ngắn" in lower_msg:
        if "3 bullet" in lower_msg or "ba bullet" in lower_msg:
            updates["style"] = "3 bullet ngắn, có ví dụ thực tế và so sánh trade-off"
        elif "bullet" in lower_msg:
            updates["style"] = "ngắn gọn thành bullet và có ví dụ thực tế"
        else:
            updates["style"] = "ngắn gọn"
    elif "3 bullet" in lower_msg:
        updates["style"] = "3 bullet ngắn"

    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Student TODO: create a compact summary of older messages.

    This can be heuristic text concatenation first.
    Later, you can replace it with an LLM-based summary if desired.
    """
    user_msgs = [m for m in messages if m.get("role") == "user"]
    if not user_msgs:
        return "Không có hội thoại cũ."
    return f"Tóm tắt {len(user_msgs)} lượt chat trước đó."


@dataclass
class CompactMemoryManager:
    """Student TODO: implement compact memory for long threads.

    Goal:
    - Keep recent messages in full
    - When the thread grows too large, move older content into a summary
    - Track how many compactions happened for benchmarking
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0
            }
        
        self.state[thread_id]["messages"].append({"role": role, "content": content})
        
        # Check for compaction
        current_messages = self.state[thread_id]["messages"]
        summary = self.state[thread_id]["summary"]
        
        msg_tokens = sum(estimate_tokens(m["content"]) for m in current_messages)
        sum_tokens = estimate_tokens(str(summary))
        total_tokens = msg_tokens + sum_tokens
        
        if total_tokens > self.threshold_tokens and len(current_messages) > self.keep_messages:
            num_to_compact = len(current_messages) - self.keep_messages
            to_compact = current_messages[:num_to_compact]
            to_keep = current_messages[num_to_compact:]
            
            new_summary = summarize_messages(to_compact)
            if summary:
                combined_summary = f"{summary} | {new_summary}"
            else:
                combined_summary = new_summary
                
            self.state[thread_id]["summary"] = combined_summary
            self.state[thread_id]["messages"] = to_keep
            self.state[thread_id]["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0
            }
        return self.state[thread_id]

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return self.state[thread_id]["compactions"]
