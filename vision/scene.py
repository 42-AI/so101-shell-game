from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class SceneObject:
    id: str
    label: str
    bbox: list[int]
    center_pixel: list[int]
    confidence: float
    position: Optional[list[float]] = None


@dataclass
class Scene:
    objects: list[SceneObject]

    def to_dict(self) -> dict:
        return {"objects": [asdict(obj) for obj in self.objects]}
