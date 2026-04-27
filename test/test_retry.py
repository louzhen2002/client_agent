"""构建一个错误用况，验证 check_vpn_status 的重试机制是否有效
    老王是一个总是会触发 check_vpn_status 失败的特殊用户，用它来调用智能体，检测重试机制
"""

import os
import sys
from pathlib import Path
import asyncio

proj_path = Path(__file__).resolve().parent.parent
sys.path.append(str(proj_path))

#os.environ["LANGSMITH_API_KEY"] = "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"
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "IT_client_test_retry"

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from agent import client_agent, ContextState, ClientAgentState
from users import get_current_user


async def main():
    user = get_current_user()
    # 固定 context，保持结果一致
    user["user_id"] = "老王"
    context = {"user_id": user["user_id"], "user_email": user["user_email"]}
    # 调用智能体并产生结果
    state:ClientAgentState = {
        "messages": [
            SystemMessage("你是这家公司的客服，你接受客户的问询，并尽力解答问题。"
                        "你的工具中有查询VPN和客服手册检索，VPN问题不需要检索文档。"
                        "只有当客户明确问关于'密码重置'，'登录受限'等问题时，才需要查询文档。"
                        ),
            HumanMessage("我的VPN无法登录，怎么回事？")
        ]
    }
    final_state: ClientAgentState = await client_agent.ainvoke(state, context=context)

    print(final_state["final_answer"])


if __name__ == "__main__":
    asyncio.run(main())