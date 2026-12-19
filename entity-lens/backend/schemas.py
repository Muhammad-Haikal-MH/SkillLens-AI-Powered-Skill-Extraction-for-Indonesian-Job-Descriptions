from pydantic import BaseModel, Field


MAX_TEXT_LENGTH = 10_000


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)


class EntityResult(BaseModel):
    text: str
    label: str
    start: int
    end: int


class PredictResponse(BaseModel):
    entities: list[EntityResult]
