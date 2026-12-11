"""Serve the CIFAR-10 demo and forward uploads to the prediction API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.staticfiles import StaticFiles
import httpx


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    catalog_path = Path(os.environ.get("DEMO_CATALOG", "/app/metadata/demo.json"))
    app.state.catalog = catalog_path.read_bytes()
    with httpx.Client(base_url=os.environ["WRAPPER_URL"], timeout=10.0) as client:
        app.state.client = client
        yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ready"}


@app.get("/api/catalog")
def catalog(request: Request) -> Response:
    return Response(content=request.app.state.catalog, media_type="application/json")


@app.post("/api/predict")
def predict(file: UploadFile, request: Request) -> Response:
    client: httpx.Client = request.app.state.client
    upload = (file.filename or "image", file.file, file.content_type)
    try:
        response = client.post("/predict", files={"file": upload})
        response.raise_for_status()
    except httpx.TimeoutException as error:
        raise HTTPException(504, "Сервис долго не отвечает. Попробуйте ещё раз.") from error
    except httpx.RequestError as error:
        raise HTTPException(
            503, "Сервис предсказаний недоступен. Попробуйте ещё раз позже."
        ) from error
    except httpx.HTTPStatusError as error:
        if error.response.status_code in (400, 415, 422):
            raise HTTPException(
                422, "Не удалось прочитать файл. Выберите PNG или JPEG."
            ) from error
        raise HTTPException(
            502, "Сервис не смог обработать изображение. Попробуйте ещё раз позже."
        ) from error
    return Response(content=response.content, media_type="application/json")


app.mount("/", StaticFiles(directory=Path(__file__).with_name("demo_static"), html=True))
