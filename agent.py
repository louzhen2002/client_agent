"""一个IT公司内部客服智能体，能回答：

    "如何重置密码？"（查内部文档）

    "我的 VPN 连不上，帮我查一下状态"（调 VPN API）

    "刚才那个问题的答案发我邮箱"（发邮件）

    实现方式：
        一个StateGraph 两个节点，一个LLM_Call 一个 Tool_Call。事实上相当于 create_agent，
        但是我们不用create_agent来实现，是为了以后扩展结点方便。

        LLM_Call 分析问题，产生工具调用或者最终结果。
        Tool_Call 根据LLM的消息，调用工具，并返回ToolMessage。
"""
from typing import (
    List,
    Literal, 
    TypedDict, 
    Annotated,
    cast,
    Union
)
import random
import operator
import logging
import asyncio

# 初始化日志记录
logging.basicConfig(filename="log/retry.log",
                    filemode="at",
                    format="%(asctime)s %(message)s")
logger = logging.getLogger()

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage, BaseMessage
from langchain_core.documents import Document
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langgraph.prebuilt import ToolRuntime
from langchain_deepseek import ChatDeepSeek
from tenacity import retry, stop_after_attempt, wait_exponential, RetryError
from circuitbreaker import circuit

from client_vector_store import get_client_vector
from users import get_current_user
from rate_limiter import InMemoryRateLimiter


model = ChatDeepSeek(model="deepseek-chat")
llm_call_limiter = InMemoryRateLimiter()

class ClientAgentState(TypedDict):
    """智能体工作 State"""
    messages: Annotated[List[BaseMessage], add_messages]
    final_answer: str

    tool_calls: Annotated[List[str], operator.add]


class ContextState(TypedDict):
    """运行时传给智能体的客户信息"""
    user_id: str
    user_email: str


@tool
async def search_docs(query: str)->str:
    """搜索客服手册，寻找与用户问题相关的信息
        args:
            - query str 查询关键字
        retrun:
            - 查询到的文档，以"\\n"分割
    """
    vector_store = get_client_vector()
    docs = await vector_store.asimilarity_search(query)

    return "\n".join(doc.page_content for doc in docs)


@circuit(expected_exception=RuntimeError)
async def check_vpn_status_citcuit(runtime: ToolRuntime[ContextState])->Literal["故障", "正常"]:
    try:
        return await check_vpn_status_retry(runtime)
    except RetryError as e:
        logger.warning(f"check_vpn_status 连续三次失败，触发熔断")
        raise


@retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=1, max=10),
        before_sleep= lambda retryState: logger.warning(f"check_vpn_status 调用失败：{retryState.outcome.exception}\n重试: {retryState.attempt_number} 次")
)
async def check_vpn_status_retry(runtime: ToolRuntime[ContextState])->Literal["故障", "正常"]:
    user_id = runtime.context.get("user_id", None)
    if not user_id:
        raise ValueError("缺乏用户ID")
    
    # 随机API失败，用于模拟实际场景中一个不好用的API
    if random.random() < 0.3:
        raise RuntimeError("随机API系统错误") 
    
    # 测试专用，老王是一个可怜的，VPN永远修不好的用户
    if user_id == "老王":
        raise RuntimeError("人造的出错测试")
    #############################################

    if random.random() > 0.9:
        return "故障"
    else:
        return "正常"


@tool
async def check_vpn_status(runtime: ToolRuntime[ContextState])->Union[Literal["故障", "正常"], str]:
    """查询客户的VPN状态，从 context 中获取用户id
        return
            - str VPN状态，
    """
    try:
        result = await check_vpn_status_citcuit(runtime)
    except RetryError as e:
        return "三次重试依然调用失败，请联系管理员，或稍后再试"
    
    return result


@tool
def send_email(subject:str, body:str, runtime: ToolRuntime[ContextState], to:str=None)->str:
    """发送邮件
        args:
            - subject str 邮件主题
            - body str 邮件内容
            - to str 可选，收件人地址，未指定时，从context中读取用户email
        return:
            邮件发送结果
    """
    to = to if to else runtime.context.get("user_email", None)
    if not to:
        raise ValueError("没有收件人邮箱地址，发送失败")
    return f"发送邮件到{to}成功"


tools = [search_docs, check_vpn_status, send_email]
tool_map = {tool.name : tool for tool in tools}


async def llm_node(state: ClientAgentState, runtime: Runtime[ContextState])->ClientAgentState:
    """LLM 调用，向LLM传入消息队列。
    返回 [AIMessage]
    """
    # 为LLM node 加入限流功能，一分钟之内只能调用5次
    messages = state["messages"]

    user_id = runtime.context["user_id"]
    if not llm_call_limiter.is_allowed(user_id):
        return {
            "messages": [AIMessage("LLM 调用超出最大限额，请稍后再试")],
            "final_answer": "LLM 调用超出最大限额，请稍后再试"
        }
        #raise RuntimeError(f"LLM 调用超出最大限额，请稍后再试")

    model_with_tools = model.bind_tools(tools)
    resp = await model_with_tools.ainvoke(messages)
    new_state = {
        "messages": [resp]
    }
    if resp.content:
        new_state["final_answer"] = resp.content
    return new_state


async def toolcall_node(state: ClientAgentState, runtime: Runtime[ContextState])->ClientAgentState:
    """调用工具，根据最后一条AI消息中的 tool_calls 列表，依次调用所有工具。
    返回所有的工具调用结果。
    """
    last_ai_message = state["messages"][-1]
    if not isinstance(last_ai_message, AIMessage):
        raise ValueError("消息队列中的最后一条必须是AIMessage才能调用工具")
    
    msgs = []
    tool_calls = []
    for tool in last_ai_message.tool_calls:
        try:
            tool_name = tool["name"]
            args = tool["args"].copy()
            args["runtime"] = ToolRuntime(context=runtime.context,
                                          state=state,
                                          config=None,
                                          stream_writer=None,
                                          tool_call_id=tool["id"],
                                          store=runtime.store
                                          )
            actual_tool = tool_map[tool_name]
            if hasattr(actual_tool, "ainvoke"):
                result = await actual_tool.ainvoke(args)
            else:
                result = await asyncio.to_thread(actual_tool.invoke, args)
            #result = tool_map[tool_name].invoke(args)
            msgs.append(ToolMessage(result, tool_call_id=tool["id"]))
            tool_calls.append(tool_name)
        except Exception as e:
            msgs.append(ToolMessage(f"工具调用失败: {e}", tool_call_id=tool["id"]))
    return{
        "messages": msgs,
        "tool_calls": tool_calls
    }


async def should_call_tool(state: ClientAgentState)->str:
    """根据当前状态，决定流程是否继续。
    如果消息中包含工具调用，流程继续，调用工具节点。
    否则退出，流程结束。
    """
    last_ai_message: AIMessage = state["messages"][-1]
    if last_ai_message.tool_calls:
        return "toolcall_node"
    else:
        return END

    
client_agent_builder = StateGraph(ClientAgentState, context_schema=ContextState)
# 添加节点
client_agent_builder.add_node(llm_node)
client_agent_builder.add_node(toolcall_node)

client_agent_builder.add_edge(START, "llm_node")
client_agent_builder.add_conditional_edges("llm_node",
                                           should_call_tool,
                                           ["toolcall_node", END])
client_agent_builder.add_edge("toolcall_node", "llm_node")


client_agent = client_agent_builder.compile()

user = get_current_user()

if __name__ == "__main__":

    query = input("请问有什么能帮到你？\n")
    state:ClientAgentState = {
        "messages": [
            SystemMessage("你是这家公司的客服，你接受客户的问询，并尽力解答问题。"
                          "你的工具中有查询VPN和客服手册检索，VPN问题不需要检索文档。"
                          "只有当客户明确问关于'密码重置'，'登录受限'等问题时，才需要查询文档。"
                          ),
            HumanMessage(query)
        ],
        "final_answer": ""
    }

    while True:
        try:
            result = client_agent.invoke(state, 
                                        context={"user_id": user["user_id"], "user_email": user["user_email"]}
                                        )
            print(result["final_answer"])
            print()

            query = input()
            state = result
            state["messages"].append(HumanMessage(query))
        except KeyboardInterrupt:
            break