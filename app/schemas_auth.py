from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, SecretStr, StringConstraints


class Credentials(BaseModel):
    username: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=128, pattern=r"^[^\x00]+$"
        ),
    ]
    password: SecretStr = Field(min_length=1, max_length=1024)


class RegisteredUser(BaseModel):
    id: UUID
    username: str


class AccessToken(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
