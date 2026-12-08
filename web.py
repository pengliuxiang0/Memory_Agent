import logging
import os
from dotenv import load_dotenv
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from utils.web_session import MemoryAgentWeb
from typing import Any 

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
runtime = MemoryAgentWeb()

app = FastAPI(title="Memory Agent", description="FastAPI",version="1.0.0",docs_url="/api/docs" )
@app.get("/")
def webindex() -> FileResponse:
    return FileResponse(Path(__file__).parent / "web" / "index.html", media_type="text/html")

@app.post("/api/chat")
def chat(payload: dict) -> dict[str,Any]: 
    user_id = payload.get("user_id", "学员")
    thread_id = payload.get("thread_id", "1")
    message = payload.get("message", "你好")
    project_id = payload.get("project_id", "memory_agent")

    logging.info(f"chat for {user_id}, thread_id={thread_id}, message={message}")
    runtime._append_message(user_id, thread_id, "user", message)
    try:
        with runtime._agent_lock:
            result = runtime.get_agent().invoke(message, user_id, thread_id, project_id)
        runtime.record_session(user_id, thread_id, message) 
    except Exception as e:
        logging.error(f"chat error: {e}")
        raise HTTPException(status_code=500, detail=f"Agent 暂时无法响应： Chat error: {e}")
    messages = result.get("messages", [])
    
    reply = str(messages[-1].content) if messages else ""
    logging.info(f"messages: {reply}")
    runtime._append_message(user_id, thread_id, "assistant", reply) 
    return {"reply": reply,"trace": result.get("trace", []), "key_frames": result.get("key_frames", [])}


@app.get("/api/sessions")
def sessions(user_id: str="学员") -> dict[str,Any]:
    logging.info(f"list sessions for {user_id}")
    return {"results": runtime.list_sessions(user_id)}

@app.post("/api/sessions")
def create_session(payload: dict) -> dict[str,Any]:
    # user_id: str="学员",thread_id: str="1", first_message: str="新对话"
    user_id = payload.get("user_id", "学员")
    thread_id = payload.get("thread_id", "1")
    first_message = payload.get("first_message", "新对话")
    logging.info(f"create session for {user_id}, thread_id={thread_id}")
    runtime.record_session(user_id, thread_id, first_message)
    return {"thread_id": thread_id, "title": first_message}

@app.get("/api/sessions/{thread_id}")
def session(thread_id:str,user_id:str) -> dict[str,Any]: 
    try:
        return {"messages":runtime.session_messages(user_id, thread_id)}
    except Exception as e:
        raise HTTPException(status_code=500,detail="报错了")
@app.delete("/api/sessions/{thread_id}")
def delete_session(thread_id:str,user_id:str) -> dict[str,str]:
    try:
        runtime.delete_session(user_id, thread_id)
        return {"status": "deleted"}
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except Exception as error:
        logging.error(f"delete session error: {error}")
        raise HTTPException(status_code=500, detail=f"会话暂时无法删除：{type(error).__name__}") from error

@app.get("/api/memories")
def memories(user_id: str="学员", thread_id: str="1",project_id: str="memory_agent") -> dict[str,Any]:
    logging.info(f"list memories for {user_id}, thread_id={thread_id}")
    try:
        with runtime._agent_lock:
            result = runtime.get_agent().memory.get_all(filters={"user_id":user_id, "thread_id":thread_id, "project_id":project_id})
        return {"results": result.get("results", result) if isinstance(result, dict) else result}
    except Exception as e:
        logging.error(f"list memories error: {e}")
        raise HTTPException(status_code=500, detail=f"Agent 暂时无法响应： List memories error: {e}")

if __name__ == "__main__":
    import uvicorn 
    uvicorn.run("web:app", host=os.getenv("WEB_HOST"), 
                port=int(os.getenv("WEB_PORT")), reload=False)

