from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Student TODO: read JSON conversations from disk."""
    import json
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def recall_points(answer: str, expected: list[str]) -> float:
    """Student TODO: return 0 / 0.5 / 1 depending on how many expected facts appear."""
    if not expected:
        return 1.0
    ans_lower = answer.lower()
    found = sum(1 for item in expected if item.lower() in ans_lower)
    ratio = found / len(expected)
    if ratio == 1.0:
        return 1.0
    elif ratio >= 0.5:
        return 0.5
    elif ratio > 0.0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Student TODO: add a lightweight quality score for offline mode."""
    rec = recall_points(answer, expected)
    if len(answer.strip()) < 15:
        return rec * 0.5
    return rec


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Student TODO: evaluate one agent over many conversations.

    Pseudocode:
    1. Feed all turns to the agent.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Ask recall questions in a fresh thread.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """
    import shutil
    
    # Clean profiles state directory to guarantee isolated runs
    profiles_dir = config.state_dir / "profiles"
    if profiles_dir.exists():
        try:
            shutil.rmtree(profiles_dir)
        except Exception:
            pass
    profiles_dir.mkdir(parents=True, exist_ok=True)

    total_agent_tokens = 0
    total_prompt_tokens = 0
    recall_scores = []
    quality_scores = []
    total_compactions = 0

    for conv in conversations:
        user_id = conv["user_id"]
        conv_id = conv["id"]
        
        # Feed the conversations turns
        for turn in conv["turns"]:
            agent.reply(user_id=user_id, thread_id=conv_id, message=turn)
            
        # Accumulate token metrics for the standard chat
        total_agent_tokens += agent.token_usage(conv_id)
        total_prompt_tokens += agent.prompt_token_usage(conv_id)
        total_compactions += agent.compaction_count(conv_id)
        
        # Ask recall questions in a fresh session/thread
        for idx, q_item in enumerate(conv["recall_questions"]):
            q_thread_id = f"recall-{conv_id}-{idx}"
            q_res = agent.reply(user_id=user_id, thread_id=q_thread_id, message=q_item["question"])
            
            ans_text = q_res["response"]
            rec = recall_points(ans_text, q_item["expected_contains"])
            qual = heuristic_quality(ans_text, q_item["expected_contains"])
            
            recall_scores.append(rec)
            quality_scores.append(qual)
            
            # Incorporate prompt/response token usage of the recall queries
            total_agent_tokens += agent.token_usage(q_thread_id)
            total_prompt_tokens += agent.prompt_token_usage(q_thread_id)
            total_compactions += agent.compaction_count(q_thread_id)

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    # Read memory file growth in bytes
    mem_growth = 0
    if hasattr(agent, "memory_file_size"):
        for p_file in profiles_dir.glob("*.md"):
            mem_growth += p_file.stat().st_size

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=mem_growth,
        compactions=total_compactions
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Student TODO: print a markdown table or tabulated output."""
    from tabulate import tabulate
    
    headers = [
        "Agent Name",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions"
    ]
    data = []
    for r in rows:
        data.append([
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.2%}" if r.recall_score is not None else "N/A",
            f"{r.response_quality:.2%}" if r.response_quality is not None else "N/A",
            r.memory_growth_bytes,
            r.compactions
        ])
    return tabulate(data, headers=headers, tablefmt="github")


def main() -> None:
    """Student TODO: run both benchmark suites.

    Required benchmark sections:
    - Standard benchmark from `data/conversations.json`
    - Long-context stress benchmark from `data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as the solved lab:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """
    config = load_config(Path(__file__).resolve().parent.parent)
    
    std_convs = load_conversations(config.data_dir / "conversations.json")
    stress_convs = load_conversations(config.data_dir / "advanced_long_context.json")
    
    print("=== RUNNING STANDARD BENCHMARK ===")
    baseline_agent = BaselineAgent(config=config, force_offline=True)
    advanced_agent = AdvancedAgent(config=config, force_offline=True)
    
    std_baseline_res = run_agent_benchmark("Baseline Agent (Std)", baseline_agent, std_convs, config)
    std_advanced_res = run_agent_benchmark("Advanced Agent (Std)", advanced_agent, std_convs, config)
    
    print("\nStandard Benchmark Results:")
    print(format_rows([std_baseline_res, std_advanced_res]))
    
    print("\n=== RUNNING STRESS BENCHMARK (LONG CONTEXT) ===")
    baseline_stress_agent = BaselineAgent(config=config, force_offline=True)
    advanced_stress_agent = AdvancedAgent(config=config, force_offline=True)
    
    stress_baseline_res = run_agent_benchmark("Baseline Agent (Stress)", baseline_stress_agent, stress_convs, config)
    stress_advanced_res = run_agent_benchmark("Advanced Agent (Stress)", advanced_stress_agent, stress_convs, config)
    
    print("\nStress Benchmark Results:")
    print(format_rows([stress_baseline_res, stress_advanced_res]))


if __name__ == "__main__":
    main()
