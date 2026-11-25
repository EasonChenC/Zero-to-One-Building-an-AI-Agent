"""任务完成后的 Skill 积累决策。

模型可以提出候选内容，但是否进入持久化阶段由可检查的证据门控。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Verification:
    passed: bool
    evidence: tuple[str, ...] = ()
    source: Literal["test", "artifact", "user", "other"] = "other"


@dataclass(frozen=True)
class AcquisitionDecision:
    action: Literal["skip", "create", "update"]
    reason: str


def decide_acquisition(
    *,
    task_status: str,
    verification: Verification,
    reusable: bool,
    novel: bool,
    existing_skill: bool,
    safe_to_persist: bool,
) -> AcquisitionDecision:
    """按确定性门控判断是否进入候选 Skill 阶段。

    ``reusable``、``novel`` 可以由反思模型提出，但必须建立在 trace 和
    ``verification.evidence`` 上。函数不生成 Skill，也不直接写磁盘。
    """
    if task_status != "completed":
        return AcquisitionDecision("skip", "任务没有正常完成")
    if not verification.passed or not verification.evidence:
        return AcquisitionDecision("skip", "缺少可核实的成功证据")
    if not reusable:
        return AcquisitionDecision("skip", "方法只适用于当前任务")
    if not novel:
        return AcquisitionDecision("skip", "已有 Skill 已覆盖该方法")
    if not safe_to_persist:
        return AcquisitionDecision("skip", "候选内容未通过持久化检查")
    return AcquisitionDecision("update" if existing_skill else "create", "满足技能积累入口条件")
