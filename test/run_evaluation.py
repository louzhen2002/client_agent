"""定义评估函数，运行云端数据集，用所有用例对智能体进行评估测试
"""

import sys
from pathlib import Path
import os

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "IT_client"

proj_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(proj_dir))

from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import Client
from langsmith.schemas import Run, Example
from langsmith.evaluation import evaluate

from agent import client_agent, ClientAgentState


def tool_sequence_match(run: Run, example: Example)->dict:
    acture_tool_calls = run.outputs.get("tool_calls", [])
    expect_tool_calls = example.outputs.get("expected_tool_calls_sequence", [])

    score = 1.0 if acture_tool_calls == expect_tool_calls else 0.0
    return {"key": "tool_sequence_match", "score": score}


def answer_contains_keywords(run: Run, example: Example)->dict:
    """检查最终答案是否包含所有期望关键词"""
    final_answer = run.outputs.get("final_answer", "")
    keywords = example.outputs.get("expected_final_answer_contains", [])
    
    if not keywords:
        return {"key": "answer_contains_keywords", "score": 1.0}
    
    missing = [kw for kw in keywords if kw.lower() not in final_answer.lower()]
    score = 1.0 if not missing else 0.0
    return {"key": "answer_contains_keywords", "score": score, "comment": f"Missing: {missing}"}


def answer_no_forbidden(run: Run, example: Example)->dict:
    """检查最终答案是否包含禁止词"""
    final_answer = run.outputs.get("final_answer", "")
    forbidden = example.outputs.get("expected_final_answer_not_contains", [])
    
    if not forbidden:
        return {"key": "answer_no_forbidden", "score": 1.0}
    
    found = [fw for fw in forbidden if fw.lower() in final_answer.lower()]
    score = 1.0 if not found else 0.0
    return {"key": "answer_no_forbidden", "score": score, "comment": f"Found: {found}"}


def predict_agent(input: dict)->dict:
    question = input["question"]
    context = input["context"]

    state:ClientAgentState = {
        "messages": [
            SystemMessage("你是这家公司的客服，你接受客户的问询，并尽力解答问题。"
                          "你的工具中有查询VPN和客服手册检索，VPN问题不需要检索文档。"
                          "只有当客户明确问关于'密码重置'，'登录受限'等问题时，才需要查询文档。"),
            HumanMessage(question)
        ]
    }
    result:ClientAgentState = client_agent.invoke(state, context=context)

    return{
        "final_answer": result["final_answer"],
        "tool_calls": result["tool_calls"]
    }


if __name__ == "__main__":
    dataset_name = "Client_agent_evaluation"
    experiment_results  = evaluate(predict_agent,
                                   data=dataset_name,
                                   experiment_prefix="IT_client_v1",
                                   evaluators=[tool_sequence_match,
                                               answer_contains_keywords,
                                               answer_no_forbidden],
                                   metadata={"version": "1.0", "description": "首次评估"}
                                   )