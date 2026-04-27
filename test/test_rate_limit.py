"""构建一个错误用况，验证限流机制是否生效
    通过多次调用，使得LLM调用在短时间内触达最大限额
"""

import os
import sys
from pathlib import Path
import asyncio

proj_path = Path(__file__).resolve().parent.parent
sys.path.append(str(proj_path))

#os.environ["LANGSMITH_API_KEY"] = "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"
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "IT_client_test_rate_limit"

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from agent import client_agent, ContextState, ClientAgentState
from users import get_current_user


async def main():
    user = get_current_user()
    context = {"user_id": user["user_id"], "user_email": user["user_email"]}
    # 调用智能体并产生结果
    state:ClientAgentState = {
        "messages": [
            SystemMessage("你是这家公司的客服，你接受客户的问询，并尽力解答问题。"
                        "你的工具中有查询VPN和客服手册检索，VPN问题不需要检索文档。"
                        "只有当客户明确问关于'密码重置'，'登录受限'等问题时，才需要查询文档。"
                        ),
            HumanMessage("帮我查一下如何重置密码，把结果发我邮箱")
        ]
    }
    for i in range(4):
        final_state: ClientAgentState = await client_agent.ainvoke(state, context=context)

    print(final_state["final_answer"])


if __name__ == "__main__":
    asyncio.run(main())