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
    cast
)
import random

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage, BaseMessage
from langchain_core.documents import Document
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_deepseek import ChatDeepSeek

from client_vector_store import get_client_vector


model = ChatDeepSeek(model="deepseek-chat")


@tool
def search_docs(query: str)->str:
    """搜索客服手册，寻找与用户问题相关的信息
        args:
            - query str 查询关键字
        retrun:
            - 查询到的文档，以"\\n"分割
    """
    vector_store = get_client_vector()
    docs = vector_store.similarity_search(query)

    return "\n".join(doc.page_content for doc in docs)


@tool
def check_vpn_status(user_id: str)->Literal["故障", "正常"]:
    """查询客户的VPN状态
        args:
            - user_id str 用户ID
        return
            - str VPN状态，
    """
    if random.random() > 0.9:
        return "故障"
    else:
        return "正常"
    

@tool
def send_email(to:str, subject:str, body:str)->str:
    """发送邮件
        args:
            - to str 收件人地址
            - subject str 邮件主题
            - body str 邮件内容
        return:
            邮件发送结果
    """
    return "邮件发送成功"


tools = [search_docs, check_vpn_status, send_email]
tool_map = {tool.name : tool for tool in tools}


class ClientAgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    final_answer: str


def llm_node(state: ClientAgentState)->ClientAgentState:
    """LLM 调用，向LLM传入消息队列。
    返回 [AIMessage]
    """
    messages = state["messages"]
    model_with_tools = model.bind_tools(tools)
    resp = model_with_tools.invoke(messages)
    new_state = {
        "messages": [resp]
    }
    if resp.content:
        new_state["final_answer"] = resp.content
    return new_state


def toolcall_node(state: ClientAgentState)->ClientAgentState:
    """调用工具，根据最后一条AI消息中的 tool_calls 列表，依次调用所有工具。
    返回所有的工具调用结果。
    """
    last_ai_message = state["messages"][-1]
    if not isinstance(last_ai_message, AIMessage):
        raise ValueError("消息队列中的最后一条必须是AIMessage才能调用工具")
    
    msgs = []
    for tool in last_ai_message.tool_calls:
        try:
            result = tool_map[tool["name"]].invoke(tool["args"])
            msgs.append(ToolMessage(result, tool_call_id=tool["id"]))
        except Exception as e:
            msgs.append(ToolMessage(f"工具调用失败: {e}", tool_call_id=tool["id"]))
    return{
        "messages": msgs
    }


def should_call_tool(state: ClientAgentState)->str:
    """根据当前状态，决定流程是否继续。
    如果消息中包含工具调用，流程继续，调用工具节点。
    否则退出，流程结束。
    """
    last_ai_message: AIMessage = state["messages"][-1]
    if last_ai_message.tool_calls:
        return "toolcall_node"
    else:
        return END

    
client_agent_builder = StateGraph(ClientAgentState)
# 添加节点
client_agent_builder.add_node(llm_node)
client_agent_builder.add_node(toolcall_node)

client_agent_builder.add_edge(START, "llm_node")
client_agent_builder.add_conditional_edges("llm_node",
                                           should_call_tool,
                                           ["toolcall_node", END])
client_agent_builder.add_edge("toolcall_node", "llm_node")


client_agent = client_agent_builder.compile()

query = input("请问有什么能帮到你？\n")
state:ClientAgentState = {
    "messages": [
        SystemMessage("你是这家公司的客服，你接受客户的问询，并尽力解答问题。"),
        HumanMessage(query)
    ],
    "final_answer": ""
}

while True:
    try:
        result = client_agent.invoke(state)
        print(result["final_answer"])
        print()

        query = input()
        state = result
        state["messages"].append(HumanMessage(query))
    except KeyboardInterrupt:
        break