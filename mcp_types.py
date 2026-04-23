from dataclasses import dataclass, field


@dataclass
class McpServerConfig:
    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    auto_connect: bool = False
    timeout_seconds: int = 20


@dataclass
class McpTool:
    server_name: str
    name: str
    title: str = ""
    description: str = ""
    input_schema: dict = field(default_factory=dict)
