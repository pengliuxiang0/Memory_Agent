
from gc import isenabled
import logging
import os
import re
from typing import Any
from unittest import result
from dotenv.main import logger
from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest
from langchain_core.messages import HumanMessage, content,AIMessage 

# 每轮固定召回核心记忆（身份/目标/硬约束），不依赖检索相关性
class CoreMemoryMiddleware(AgentMiddleware[AgentState,None]):
    """ 每轮常驻少量 Core Memory (身份/目标/硬约束) 不受检索相关性影响 """
    def __init__(self, memory: Any) -> None:
        self.memory = memory

    def before_model(self, state: AgentState, runtime: Any) -> dict[str,Any]:
        filters = {
            "user_id": state['user_id'],
            "thread_id": state['thread_id'],
            "project_id": state['project_id']
        }
        try:
            # 召回核心记忆
            result = self.memory.get_core(filters=filters,limit=os.getenv("MAX_CORE_MEMORIES"))
        except Exception as e:
            return {"core_memory": [],"trace":[*state.get("trace",[]),"[核心记忆] 已降级"]}
        core = result.get("results", result) if isinstance(result, dict) else result
        return {"core_memories": core,"trace":[*state.get("trace",[]),f"[核心记忆] 召回 {len(core)} 条"]}

# 按当前用户输入语义检索跨会话长期记忆；寒暄类句子会跳过
class MemoryRecallMiddleware(AgentMiddleware[AgentState,None]):
    """ 在调用模型前，按user_id 召回跨会话长期记忆 """
    def __init__(self, memory: Any) -> None:
        self.memory = memory
    def before_model(self, state: AgentState, runtime: Any) -> dict[str,Any]:
        # thread_id 管短期会话，user_id 管跨会话长期记忆，两者不能混用。
        query = ""
        message = state["messages"][-1]
        if isinstance(message, str): 
            query = message
        else: 
            query = str(message.get("context","")) if isinstance(message,dict) else str(getattr(message,"context",""))
        
        filter_text = bool(query.strip()) and not ( re.compile(r"^(你好|hello|hi|谢谢|thanks)[!！。,. ]*$", re.IGNORECASE)).fullmatch(query)
        if not filter_text:
            return {"recalled_memories":[],"trace":[*state.get("trace",[]),"[记忆] 过滤"]}
        fillers = {
            "user_id":state["user_id"],
            "thread_id":state["thread_id"],
            "project_id":state["project_id"], 
            "limit":os.getenv("MEMORY_AGENT_TOP_K"),
        }
        try:
            result = self.memory.search(query=query,fillers=fillers)
        except Exception as e:
            return {"recalled_memories":[], "trace":[*state.get("trace",[]),f"[记忆] 召回失败: {e}"]}
        memories = result.get("results", result) if isinstance(result, dict) else result
        memories = [m for m in memories if float(m.get("score",0.0)) >= float(os.getenv("RECALL_MIN_SCORE"))]
        memories = memories[:os.getenv("TOP_K_MEMORIES")]
        return {"recalled_memories":memories,"trace":[*state.get("trace",[]),f"[记忆] 召回 {len(memories)} 条"]}

# 仅当用户提到「之前/上次/回顾」等词时，召回情景对话原文
class EpisodeRecallMiddleware(AgentMiddleware[AgentState,None]):
    """ 仅在用户明确回顾历史时召回情景原文 """
    markers = ("之前","上次","历史","回顾","聊过","讨论过","当时","为什么")
    def __init__(self, memory: Any) -> None:
        self.memory = memory
    def before_model(self, state: AgentState, runtime: Any) -> dict[str,Any]:
        text = state["messages"][-1]
        query= ""
        if isinstance(text, str):
            query = text.strip()
        else:
            query = str(text.get("content", "")) if isinstance(text, dict) else str(getattr(text, "content", ""))
        if not query or not any(marker in query for marker in self.markers):
            return {"recalled_episodes":[]}
        try:
            result = self.memory.search(
                query,
                fillers={
                    "user_id":state["user_id"],
                    "thread_id":state["thread_id"],
                    "project_id":state["project_id"]
                },
                limit = os.getenv("TOP_K_EPISODES"),
            )
        except Exception as e:
            return {"recalled_episodes":[], "trace":[*state.get("trace",[]),f"[情景] 召回失败: {e}"]}
        episodes = result.get("results", result) if isinstance(result, dict) else result
        for item in episodes:
            snippet = " ".join(
                str(message.get("content",""))[:60]
                for message in item.get("messages",[])[:2]
            )
        return {"recalled_episodes":episodes,"trace":[*state.get("trace",[]),f"[情景召回] 命中={len(episodes)}"]}

# 捕获偏好、目标、约束等关键词句，保留高价值原文（相对有损摘要）
class KeyFrameMiddleware(AgentMiddleware[AgentState,None]):
    """ 在有损摘要之外保留高价值原文 """
    markers = ("偏好","主要用","请记住","目标","改为","更正","必须","不能","不要","禁止")
    def before_model(self, state: AgentState, runtime: Any) -> dict[str,Any]:
        text = state["messages"][-1]
        user_text= ""
        if isinstance(text, str):
            user_text = text.strip()
        else:
            user_text = str(text.get("content", "")) if isinstance(text, dict) else str(getattr(text, "content", ""))
        frames = list(state.get("key_frames",[]))
        if user_text and any(marker in user_text for marker in self.markers) and user_text not in frames:  
            frames.append(user_text)
        max_frames = int(os.getenv("MEMORY_AGENT_MAX_KEY_FRAMES", "8")) 
        return {"key_frames":frames[-max_frames:]}

# 从用户话里提取任务/步骤/目标，维护结构化 task_state
class TaskMiddleware(AgentMiddleware[AgentState,None]):
    """ 维护结构化任务状态 """
    def before_model(self, state: AgentState, runtime: Any) -> dict[str,Any]:
        text = state["messages"][-1]
        user_text= ""
        if isinstance(text, str):
            user_text = text.strip()
        else:
            user_text = str(text.get("content", "")) if isinstance(text, dict) else str(getattr(text, "content", ""))
        task_state = dict(state.get("task_state",{}))
        if any(word in user_text.lower() for word in ("任务","步骤","目标","task","step","goal")):
            task_state["latest_instruction"] = user_text
        return {"task_state":task_state}

# 把上面召回的 core / memory / episode / key_frames 拼进模型上下文
class PromptContextMiddleware(AgentMiddleware[AgentState,None]):
    """ 把本轮需要的长期记忆注入模型上下文 """
    def warp_model_call(self,request:ModelRequest[None],handler:Any) -> ModelRequest[Any] | AIMessage:
        state = request.state
        core_text = "\n".join(item.get("memory",str(item)) for item in state.get("core_memories",[]))
        memory_text = "\n".join(item.get("memory",str(item)) for item in state.get("recalled_memories",[]))
        
        extra = [HumanMessage(content=f"<core_memory>\n{core_text}\n</core_memoey")]
        extra.append(HumanMessage(content=f"<user_memory>\n{memory_text}\n</user_memory>"))
        episodes = state.get("recalled_episodes",[])
        if episodes:
            episode_text = "\n\n".join(
                f"[{_local_time(item.get('created_at',''))}/ {item.get('thread_id','')}]\n"
                + "\n".join(f"{message.get('role','user')}: {message.get('content','')}" for message in item.get("messages",[]))
                for item in episodes
            )
            extra.append(HumanMessage(content=f"<episodic_memory>\n{episode_text}\n</episodic_memory>"))
        if state.get("key_frames"):
            key_frames = "\n".join(state["key_frames"])
            extra.append(HumanMessage(content=f"<key_frames>\n{key_frames}\n</key_frames>"))
        summary_messages = [m for m in request.messages if is_summary_message(m)]
        recent = [m for m in request.messages if not is_summary_message(m)][os.getenv("MEMORY_AGENT_RECENT_MESSAGES"):]
        assembled = [*extra,*summary_messages,*recent]
        # if logger.isEnabledFor(logging.DEBUG):
            # for index, message in enumerate(assembled):
        
        respone = handler(request.override(messages=assembled))
        self._log_model_result(state,respone)
        return respone
# ----------模型调用后（观测 / 落库）---------------
# 记录工具调用与返回结果日志
class ToolTraceMiddleware(AgentMiddleware[AgentState,None]):
    """在模型调用后扫描新出现的工具调用及其结果并打印，让工具使用可见。

    工具调用会经历「模型产出 tool_calls → 工具执行 → 结果回填」多个轮次，
    用 state 中已打印的消息下标去重，避免同一工具被重复记录。"""
    def after_model(self, state: AgentState, runtime: Any) -> dict[str,Any]:
        messages = state.get("messages",[])
        start = state.get("tool_logged",0)
        for message in messages[start:]:
            mtype = getattr(message,"type","")
            if mtype == "ai":
                for call in getattr(message,"tool_calls",None) or []:
                    logger.info(" [工具调用] %s: %s", call.get("name",""), call.get("args",{}))
            elif mtype == "tool":
                name = getattr(message,"name","") or ""
                # logger.info(" [工具结果] %s -> %s" ,name, content(message)[:100])
        return {"tool_logged":len(messages)}

# 检测并记录对话压缩/摘要消息
class SummaryMiddleware(AgentMiddleware[AgentState,None]):
    """ 在 SummarizationMiddleware 触发后打印压缩出的对话摘要，让「压缩对话」可见。
    摘要被存成 messages 里的一条 HumanMessage，通过比较其内容是否变化来去重，
    只在该线程摘要首次生成或更新时打印一次。 """
    def after_model(self, state: AgentState, runtime: Any) -> dict[str,Any]:
        current:str|None = None
        for message in state.get("messages",[]):
            if getattr(message,"type","") != "human":
                continue
            text = str(getattr(message,"content",""))
            if text.startswith("Here is a summary of the conversation to date"):
                current = text
                break
        if current and current != state.get("summary_seen"):
            logger.info("  [压缩对话] %s", current[60])
        return {"summary_seen": current}

# 最终文本回复后，经写入门控把有价值的问答写入记忆后端
class MemoryWriteMiddleware(AgentMiddleware[AgentState, None]):
    """模型回复后执行写入门控，再把有长期价值的对话交给记忆后端。"""
    def __init__(self, memory: Any) -> None:
        self.memory = memory

    def after_model(self, state: AgentState, runtime: Any) -> dict[str, Any]:
        messages = state.get("messages", [])
        if not messages:
            return {}
        last = messages[-1]
        # after_model 在每一次模型调用后都会触发，包括工具轮。工具轮返回的是只带
        # tool_calls、content 为空的 AIMessage，此时跳过，等最终答复那轮再写。
        if getattr(last, "type", "") == "ai" and getattr(last, "tool_calls", None):
            return {}
        # 只在最终文本答复那轮落记忆；构造 [user, assistant] 交互单元。
        # 不能取 state[-2:]：带工具的轮次末尾是 [工具结果, 答复]，用户原话在更前面，
        # 取错了会因没有 user 角色而被写入门控拒绝，导致整轮不存档。
        if getattr(last, "type", "") != "ai":
            return {}
        user_msg = next((message for message in reversed(messages) if getattr(message, "type", "") == "human"), None)
        if user_msg is None:
            return {}
        user_msg_dict = {
            "role": "user",
            "content": getattr(user_msg, "content", ""),

        }
        last_msg_dict = {
            "role": "assistant",
            "content": getattr(last, "content", ""),

        }
        exchange = [user_msg_dict, last_msg_dict]
        # 写入门控由后端 add() 统一执行；这里只负责把结果转为 trace，避免重复判定。
        try:
            result = self.memory.add(
                exchange,
                user_id=state["user_id"],
                metadata={
                    "source": "explicit",
                    "thread_id": state["thread_id"],
                    "project_id": state.get("project_id"),
                },
            )
        except Exception as error:
            return {"trace": [*state.get("trace", []), f"[写入] 已降级={type(error).__name__}"]}
        results = result.get("results", result) if isinstance(result, dict) else result
        if not results:
            reason = result.get("skip_reason", "noop") if isinstance(result, dict) else "noop"
            logger.info("  [写入] 已跳过=%s", reason)
            return {"trace": [*state.get("trace", []), f"[写入] 已跳过={reason}"]}
        for item in results:
            event = str(item.get("event", "ADD")).upper()
            logger.info("  [写入] 决策=%s | %s", event, item.get("memory", str(item))[:100])
        return {"trace": [*state.get("trace", []), f"[写入] 决策={results[-1].get('event', 'ADD')}"]}

# 整体链路：召回 → 注入 Prompt → 调模型 → 追踪/摘要 → 写回记忆。
middlewares = {
    "core_memory": CoreMemoryMiddleware,
    "memory_recall": MemoryRecallMiddleware,
    "episode_recall":EpisodeRecallMiddleware,
    "key_frame":KeyFrameMiddleware,
    "task_middleware":TaskMiddleware,
    "prompt_context":PromptContextMiddleware,
    "tool_trace":ToolTraceMiddleware,
    "summary_middleware":SummaryMiddleware,
    "memory_write":MemoryWriteMiddleware,

}