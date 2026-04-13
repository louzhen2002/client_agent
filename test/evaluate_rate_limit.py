"""限流器功能测试
从 evaluation_case.json 中读取所有用例，依次执行并形成评估结果。
"""

import json
import sys
from pathlib import Path
import os
import time

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "IT_client_rate_limit"

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

proj_dir = Path(__file__).resolve().parent.parent
case_path = proj_dir / "test/evaluation_case.json"
sys.path.append(str(proj_dir))

from agent import client_agent, ContextState, ClientAgentState
from users import get_current_user

with open(case_path, "rt", encoding="utf-8") as f:
    cases = json.load(f)


user = get_current_user()
state:ClientAgentState = {
    "messages": [
        SystemMessage("你是这家公司的客服，你接受客户的问询，并尽力解答问题。"
                        "你的工具中有查询VPN和客服手册检索，VPN问题不需要检索文档。"
                        "只有当客户明确问关于'密码重置'，'登录受限'等问题时，才需要查询文档。"
                        ),
        HumanMessage("我的VPN无法登录，怎么回事？")]
    }
context = {"user_id": user["user_id"], "user_email": user["user_email"]}

try:
    for i in range(5):
        final_state: ClientAgentState = client_agent.invoke(state, context=context)
except RuntimeError as e:
    if "LLM 调用超出最大限额" in str(e):
        print("限流器触发")

print("等待 60 秒...")
time.sleep(60)
final_state: ClientAgentState = client_agent.invoke(state, context=context)
print(f"这应该是一次成功调用: {final_state['final_answer']}")