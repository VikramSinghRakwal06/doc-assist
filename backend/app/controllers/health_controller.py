from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.config.database import engine


class HealthController:
    @classmethod
    async def health(cls):
        checks = {"postgresql": "ok", "pgvector": "ok"}
        try:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
                extension = await conn.execute(
                    text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
                )
                if extension.scalar_one_or_none() is None:
                    checks["pgvector"] = "error"
        except Exception:
            checks["postgresql"] = "error"
            checks["pgvector"] = "error"

        healthy = all(value == "ok" for value in checks.values())
        return JSONResponse(
            status_code=200 if healthy else 503,
            content={"data": {"status": "ok" if healthy else "degraded", **checks}},
        )
