from enum import Enum


class AppMode(str, Enum):
    PAPER = "paper"
    SHADOW = "shadow"
    LIVE = "live"


class DecisionAction(str, Enum):
    ENTER = "enter"
    SCALE_IN = "scale_in"
    REJECT = "reject"
    REDUCE = "reduce"
    EXIT = "exit"
    PAUSE = "pause"


class OrderStatus(str, Enum):
    SIMULATED = "simulated"
    PENDING = "pending"
    EXECUTED = "executed"
    REJECTED = "rejected"


class SystemStatus(str, Enum):
    RUNNING = "running"
    PAUSED = "paused"
    KILLED = "killed"
