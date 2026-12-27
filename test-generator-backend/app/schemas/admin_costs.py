"""Response of GET /api/v1/admin/costs. Field names are the contract the owner's cost page reads
(front: src/lib/costDashboardApi.ts); do not rename or drop one without changing both."""
from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Out(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class CostTotals(_Out):
    calls: int
    input_tokens: int
    output_tokens: int
    cost_inr: float


class CostByFeature(CostTotals):
    feature: str
    label: str
    cost_per_call_inr: float


class CostByDay(_Out):
    day: str            # YYYY-MM-DD, IST
    feature: str
    calls: int
    cost_inr: float


class CostByModel(CostTotals):
    model: str


class CostInstitute(_Out):
    institute_id: str
    name: str
    calls: int
    cost_inr: float


class CostTeacher(_Out):
    teacher_id: str
    name: str
    institute_name: str
    calls: int
    cost_inr: float


class CostReport(_Out):
    currency: Literal["INR"] = "INR"
    from_: str = Field(alias="from")      # "from" in the JSON; a python keyword as a name
    to: str
    generated_at: str
    totals: CostTotals
    by_feature: List[CostByFeature]
    by_day: List[CostByDay]
    by_model: List[CostByModel]
    top_institutes: List[CostInstitute]
    top_teachers: List[CostTeacher]
    unattributed_cost_inr: float
