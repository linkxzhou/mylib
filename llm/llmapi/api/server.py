"""FastAPI 应用入口

运行方式：
    cd llmapi
    uvicorn api.server:app --host 0.0.0.0 --port 18089 --reload

测试：
    curl http://localhost:18089/health
    curl http://localhost:18089/v1/models
    curl -X POST http://localhost:18089/v1/chat/completions \\
      -H "Content-Type: application/json" \\
      -d '{"model":"openai/gpt-4o","messages":[{"role":"user","content":"你好"}]}'
"""
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import chat, completions, embeddings, models, rerank
from utils.log import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("LLM API 服务启动")
    yield
    logger.info("LLM API 服务关闭")


def create_app() -> FastAPI:
    app = FastAPI(
        title="LLM API",
        description="统一多 Provider LLM API（OpenAI 兼容格式）",
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 请求日志中间件
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.time()
        response = await call_next(request)
        duration = round((time.time() - start) * 1000, 1)
        logger.info(f"{request.method} {request.url.path} → {response.status_code} ({duration}ms)")
        return response

    # 全局异常处理
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"未处理异常: {exc}")
        return JSONResponse(
            status_code=500,
            content={"error": {"message": str(exc), "type": "internal_error"}},
        )

    # 注册路由
    app.include_router(models.router, tags=["Models"])
    app.include_router(chat.router,   tags=["Chat"])
    app.include_router(completions.router, tags=["Completions"])
    app.include_router(embeddings.router,  tags=["Embeddings"])
    app.include_router(rerank.router,      tags=["Rerank"])

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=18089, reload=False)
