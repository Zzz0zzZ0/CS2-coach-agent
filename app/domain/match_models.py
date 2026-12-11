from typing import Any, Dict, List
from pydantic import BaseModel, Field, ConfigDict, field_validator


def validate_rounds(rounds):
    if not isinstance(rounds, list) or not rounds:
        raise ValueError("empty_rounds")
    seen = set()
    for index, row in enumerate(rounds):
        number = row.get("round_number") if isinstance(row, dict) else None
        if type(number) is not int or number <= 0 or number in seen:
            raise ValueError(f"rounds[{index}].round_number must be a unique positive integer")
        seen.add(number)
    return rounds


class MatchWebhookPayload(BaseModel):
    match_id: str = Field(..., description="比赛唯一标识")
    map_name: str = Field(..., description="地图名称")
    rounds: List[Dict[str, Any]] = Field(..., min_length=1, description="各个回合的详细数据")
    extra_data: Dict[str, Any] = Field(default_factory=dict, description="其他未明确定义的结构数据兜底")

    model_config = ConfigDict(extra="allow")

    @field_validator("rounds")
    @classmethod
    def check_rounds(cls, rounds):
        return validate_rounds(rounds)

    @property
    def is_high_quality(self) -> bool:
        return bool(self.extra_data.get("is_high_quality", False))
