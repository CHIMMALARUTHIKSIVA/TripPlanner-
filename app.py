
from pathlib import Path
import traceback
import uvicorn

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from backend import run_travel_agent


# --------------------------------
# 1. PROJECT DIRECTORY
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

print("Project directory:", BASE_DIR)
print("Templates directory:", TEMPLATES_DIR)
print("Static directory:", STATIC_DIR)

# Verify directories and HTML file
if not TEMPLATES_DIR.exists():
    raise RuntimeError(f"Templates folder not found: {TEMPLATES_DIR}")

if not (TEMPLATES_DIR / "index.html").is_file():
    raise RuntimeError(
        f"index.html not found at: {TEMPLATES_DIR / 'index.html'}"
    )

if not STATIC_DIR.is_dir():
    raise RuntimeError(f"Static folder not found: {STATIC_DIR}")


# --------------------------------
# 2. FASTAPI APPLICATION
# --------------------------------

app = FastAPI(
    title="TripMate AI",
    description="LangGraph Multi-Agent Travel Planner",
    version="1.0.0"
)


# --------------------------------
# 3. STATIC FILE CONFIGURATION
# --------------------------------

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)


# --------------------------------
# 4. HTML TEMPLATE CONFIGURATION
# --------------------------------

templates = Jinja2Templates(
    directory=str(TEMPLATES_DIR)
)


# --------------------------------
# 5. REQUEST MODEL
# --------------------------------

class TravelRequest(BaseModel):
    message: str
    thread_id: str | None = None


# --------------------------------
# 6. HOME PAGE
# --------------------------------

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
        name="index.html",
        request=request,
        context={}
    )


# --------------------------------
# 7. TRAVEL PLANNER API
# --------------------------------

@app.post("/api/travel")
async def travel_planner(request_data: TravelRequest):

    try:
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty."
                }
            )

        result = run_travel_agent(
            user_input=user_message,
            thread_id=request_data.thread_id
        )

        return JSONResponse(
            content={
                "success": True,
                "thread_id": result["thread_id"],
                "answer": result["answer"],
                "flight_results": result["flight_results"],
                "hotel_results": result["hotel_results"],
                "itinerary": result["itinerary"],
                "llm_calls": result["llm_calls"]
            }
        )

    except Exception as e:

        print("TRAVEL PLANNER ERROR:", e)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )


# --------------------------------
# 8. HEALTH CHECK
# --------------------------------

@app.get("/health")
async def health_check():

    return {
        "status": "ok",
        "message": "AI Travel Planner API is running"
    }


# --------------------------------
# 9. FAVICON
# --------------------------------

@app.get("/favicon.ico")
async def favicon():

    return JSONResponse(content={})


# --------------------------------
# 10. RUN SERVER
# --------------------------------

if __name__ == "__main__":

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
