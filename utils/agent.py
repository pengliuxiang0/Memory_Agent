

from lzma import MODE_FAST 
import re
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentState
from pathlib import Path
from langchain_core.messages.human import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from utils.my_middlewares import middlewares

ROOT_PATH = Path(__file__).resolve().parent.parent

class AgentStateModel(AgentState,total=False):
    task_state: dict[str,Any]
    recalled_memories: list[dict[str, Any]]
    core_memories: list[dict[str, Any]]
    user_id: str
    thread_id: str
    project_id: str | None
    trace: list[str]
    key_frames: list[str]
    recalled_episodes: list[dict[str, Any]]
    tool_logged: int
    summary_seen: str | None
 


class MemoryAgent:
    def __init__(self,memory:Any | None = None, model:Any | None = None,
                 checkpointer:Any |None =None) -> None:
        self.model = model or self._default_model()
        self.checkpointer = checkpointer or InMemorySaver()
        self.memory =  memory or self._default_memory(self.model)
        self.tools = []
        self.agent = create_agent(
            model = self.model,
            system_prompt=(ROOT_PATH / "prompts" / "system.md").read_text(encoding="utf-8"),
            tools=self.tools,
            state_schema=AgentStateModel,
            middleware=[
                middlewares["core_memory"](self.memory), 
                middlewares["memory_recall"](self.memory),
                middlewares["episode_recall"](self.memory),
                middlewares["key_frame"](),
                middlewares["task_middleware"](),
                middlewares["prompt_context"](),
                middlewares["tool_trace"](),
                middlewares["summary_middleware"](),
                middlewares["memory_write"](self.memory),
 
                # SummarizationMiddleware(model=self.model, trigger=("messages", SUMMARY_TRIGGER), keep=("messages", MAX_RECENT_MESSAGES)),
              
            ],
            checkpointer=self.checkpointer
        )
          
    @staticmethod
    def _default_model() -> Any:
        from langchain_openai import ChatOpenAI
        import os
        return ChatOpenAI(
            model= os.getenv("LLM_MODEL", "qwen-max"),
            temperature=0, 
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url=os.getenv("API_BASE_URL"),
        )
    @staticmethod
    def _default_memory(model:Any) -> Any:
        """创建唯一的Mem0 增强记忆后端"""
        from langchain_openai import OpenAIEmbeddings
        import os
        embeddings = OpenAIEmbeddings(
            model= os.getenv("EMBEDDING_MODEL"),
            dimensions=os.getenv("EMBEDDING_DIMENSIONS"),
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url=os.getenv("API_BASE_URL"),
            check_embedding_ctx_length=False,
            tiktoken_enabled=False,
        )
        mem0_config = {
            "llm":{"provider":"langchain","config":{"model":model}},
            "embedder":{"provider":"langchain","config":{"model":embeddings}},
            "vector_store":{
                "provider":"qdrant",
                "config":{
                    "collection_name":"memory_agent",
                    "path": str(os.getenv("MEM0_VECTOR_DB")),
                    "embedding_model_dims":os.getenv("EMBEDDING_DIMENSIONS"),
                    "on_disk":True
                }
            },
            "history_db_path":str(os.getenv("MEM0_HISTORY_DB")),
            "custom_instructions": (
                    "所有记忆必须统一使用简体中文表述，专有名词、产品名和编程语言名称保留原文。"
                    "只提取用户明确陈述、脱离会话仍可理解、未来可复用的稳定原子事实；每条记忆只表达一个属性。"
                    "跳过问候、临时情绪、一次性操作、密码、令牌、支付数据和无依据的 Assistant 推断。"
                    "跳过带具体时间的一次性预约或提醒（如\"明天下午三点和客户开会\"\"提醒我下周交报告\"），"
                    "除非是长期重复的习惯或规则（如\"每周五更新周报\"）。"
                    "用户单纯提出的问题（询问某知识、某事物是什么）不是关于用户的持久事实，不提取；"
                    "仅当用户在提问中顺带陈述了稳定的个人属性时，才提取那部分属性。"
                    "Assistant 对用户事实的复述或确认、以及\"用户询问了某事\"这类对话动作描述，不得形成新记忆。"
                    "重复事实不新增。"
                ),
        }
        os.environ.setdefault("MEM0_DIR",str(os.getenv("MEM0_DIR")))
        os.environ.setdefault("MEM0_TELEMETRY","false")
        from mem0 import Memory
        return Memory.from_config(mem0_config)
        

    def invoke(self, user_text:str, user_id:str, thread_id:str, project_id:str | None = None) -> dict[str, Any]:
        return self.agent.invoke({
            "messages": [  HumanMessage(content=user_text)], 
            "user_id": user_id,
            "thread_id": thread_id,
            "project_id": project_id,
            "trace": [], 
            },
            # 这行是给 LangGraph / checkpointer 用的运行配置
            # 描述“这次怎么跑”，例如断点续跑、线程隔离，
            # checkpointer 会从这里读 thread_id。
            # thread_id 这条对话线程的主键。checkpointer（你这边的 SqliteSaver / InMemorySaver）用它区分不同会话：
            # 同一 thread_id → 读上次 checkpoint，继续同一段对话记忆
            # 不同 thread_id → 新会话，互不串话
            config={"configurable": {"thread_id": thread_id}} 
        )
 