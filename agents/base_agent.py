from abc import ABC, abstractmethod
from fastapi import APIRouter


class AgentBase(ABC):
    def __init__(self, name: str, prefix: str = "/agents"):
        self.name = name
        self.router = APIRouter(prefix=f"{prefix}/{name}", tags=[name])

    @abstractmethod
    def get_router(self) -> APIRouter:
        pass