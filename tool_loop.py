

import argparse
import os

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import MessagesState
from langgraph.prebuilt import ToolNode, tools_condition



@tool
def get_weather(city: str) -> str:
    """查询指定城市今天的天气。"""
    weather = {
        "北京": "晴，20°C",
        "上海": "多云，26°C",
        "成都": "小雨，18°C",
    }
    return weather.get(city, f"{city}：暂无天气数据")


@tool
def add(a: int, b: int) -> int:
    """计算两个整数之和。"""
    return a + b


tools = [get_weather, add]



llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen3.5:4b"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
    reasoning=False,
    temperature=0,
)
llm_with_tools = llm.bind_tools(tools)



class State(MessagesState):
    """MessagesState 已内置 messages: Annotated[list, add_messages]。"""


def agent(state: State):
    """调用模型：模型自己决定是回答还是发起 tool_calls。"""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}  # add_messages 会追加到历史里


builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))  # 自动执行 tool_calls 并生成 ToolMessage

builder.add_edge(START, "agent")


builder.add_conditional_edges(
    "agent",
    tools_condition,
    {"tools": "tools", END: END},
)

builder.add_edge("tools", "agent")

graph = builder.compile()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-q",
        "--question",
        default=None,
        help="直接传入问题（不填则交互输入）",
    )
    args = parser.parse_args()

    question = args.question or input("你: ").strip()
    if not question:
        question = "北京天气怎么样？再帮我算一下 12 + 30"

    result = graph.invoke({"messages": [HumanMessage(content=question)]})

    print("\n 完整消息链 ")
    for message in result["messages"]:
        message.pretty_print()


if __name__ == "__main__":
    main()
