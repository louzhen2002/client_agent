"""自动化执行和评估。
从 evaluation_case.json 中读取所有用例，依次执行并形成评估结果。
"""

import json
import sys
from pathlib import Path
import os
import asyncio

#os.environ["LANGSMITH_API_KEY"] = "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"
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "IT_client_async"

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

proj_dir = Path(__file__).resolve().parent.parent
case_path = proj_dir / "test/evaluation_case.json"
sys.path.append(str(proj_dir))

from agent import client_agent, ContextState, ClientAgentState
from users import get_current_user

with open(case_path, "rt", encoding="utf-8") as f:
    cases = json.load(f)


async def main():
    user = get_current_user()
    for case in cases:
        # 固定 context，保持结果一致
        context = {"user_id": user["user_id"], "user_email": user["user_email"]}
        # 调用智能体并产生结果
        state:ClientAgentState = {
            "messages": [
                SystemMessage("你是这家公司的客服，你接受客户的问询，并尽力解答问题。"
                            "你的工具中有查询VPN和客服手册检索，VPN问题不需要检索文档。"
                            "只有当客户明确问关于'密码重置'，'登录受限'等问题时，才需要查询文档。"
                            ),
                HumanMessage(case["input"])
            ]
        }
        # 返回结果和期望结果比对
        final_state: ClientAgentState = await client_agent.ainvoke(state, context=context)

        tool_call_math = (final_state["tool_calls"] == case["expected_tool_calls_sequence"])
        answer_ok = all([kw in final_state["final_answer"] for kw in case["expected_final_answer_contains"]])
        answer_bad = any([kw in final_state["final_answer"] for kw in case["expected_final_answer_not_contains"]])

        passed = tool_call_math and answer_ok and not answer_bad

        # 形成结果报告
        print(f"{case["id"]}{"."*20} {"PASS" if passed else "FAILED"}")
        if not passed:
            if not tool_call_math:
                print(f"Tool_calls: {final_state['tool_calls']}")

            if not answer_ok:
                print(f"Final_answer: {final_state['final_answer']}")

            if answer_bad:
                print(f"Bad answer: {final_state['final_answer']}")
        print("-"*60)

if __name__ == "__main__":
    asyncio.run(main())