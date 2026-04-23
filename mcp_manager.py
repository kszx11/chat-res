import json
import os

from mcp_client import McpClient
from mcp_types import McpServerConfig, McpTool


class McpManager:
    def __init__(self, config_path):
        self.config_path = config_path
        self.server_configs = {}
        self.clients = {}
        self.load_config()

    def load_config(self):
        self.server_configs = {}

        if not os.path.isfile(self.config_path):
            return

        with open(self.config_path, "r", encoding="utf-8") as infile:
            raw_config = json.load(infile)

        for raw_server in raw_config.get("servers", []):
            config = McpServerConfig(
                name=raw_server["name"],
                command=raw_server["command"],
                args=raw_server.get("args", []),
                env=raw_server.get("env", {}),
                enabled=raw_server.get("enabled", True),
                auto_connect=raw_server.get("auto_connect", False),
                timeout_seconds=raw_server.get("timeout_seconds", 20),
            )
            self.server_configs[config.name] = config

    def list_servers(self):
        server_rows = []

        for server_name in sorted(self.server_configs.keys()):
            config = self.server_configs[server_name]
            client = self.clients.get(server_name)
            server_rows.append({
                "name": config.name,
                "command": config.command,
                "args": config.args,
                "enabled": config.enabled,
                "auto_connect": config.auto_connect,
                "connected": bool(client and client.is_connected),
            })

        return server_rows

    def list_connected_servers(self):
        return sorted(
            server_name for server_name, client in self.clients.items()
            if client.is_connected
        )

    def connect_server(self, server_name):
        config = self.server_configs.get(server_name)
        if config is None:
            raise ValueError(f"Unknown MCP server: {server_name}")
        if not config.enabled:
            raise ValueError(f"MCP server is disabled: {server_name}")

        existing_client = self.clients.get(server_name)
        if existing_client and existing_client.is_connected:
            return existing_client

        client = McpClient(config)
        client.start()
        self.clients[server_name] = client
        return client

    def disconnect_server(self, server_name):
        client = self.clients.pop(server_name, None)
        if client is not None:
            client.close()

    def disconnect_all(self):
        for server_name in list(self.clients.keys()):
            self.disconnect_server(server_name)

    def list_tools(self, server_name=None):
        tool_rows = []

        server_names = [server_name] if server_name else self.list_connected_servers()
        for current_server_name in server_names:
            client = self.clients.get(current_server_name)
            if client is None or not client.is_connected:
                continue

            for tool in client.list_tools():
                tool_rows.append(
                    McpTool(
                        server_name=current_server_name,
                        name=tool.get("name", ""),
                        title=tool.get("title", ""),
                        description=tool.get("description", ""),
                        input_schema=tool.get("inputSchema", {}),
                    )
                )

        return tool_rows

    def call_tool(self, server_name, tool_name, arguments=None):
        client = self.clients.get(server_name)
        if client is None or not client.is_connected:
            client = self.connect_server(server_name)

        return client.call_tool(tool_name, arguments or {})
