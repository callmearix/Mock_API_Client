import os
import random
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

ERROR_PROBABILITY = float(os.getenv("ERROR_PROBABILITY", "0.3"))


class EmbedRequest(BaseModel):
    text: str


@app.post("/embed")
def create_embedding(request: EmbedRequest):
    text = request.text

    if text == "error429":
        raise HTTPException(status_code=429, detail="Too Many Requests")

    if text == "error500":
        raise HTTPException(status_code=500, detail="Internal Server Error")

    if text == "error502":
        raise HTTPException(status_code=502, detail="Bad Gateway")

    if text == "error503":
        raise HTTPException(status_code=503, detail="Service Unavailable")

    if text == "timeout":
        time.sleep(5)

    if random.random() < ERROR_PROBABILITY:
        raise HTTPException(status_code=500, detail="Random Server Error")

    embedding = [random.uniform(-1, 1) for _ in range(128)]

    return {"embedding": embedding}
