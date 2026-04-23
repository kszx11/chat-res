import json
import os
import queue
import subprocess
import threading
from itertools import count


class McpClient:
    def __init__(self, config):
        self.config = config
        self.process = None
        self.request_id_counter = count(1)
        self.pending_requests = {}
        self.pending_lock = threading.Lock()
        self.stdout_thread = None
        self.stderr_thread = None
        self.stderr_lines = []
        self.server_info = {}
        self.capabilities = {}

    @property
    def is_connected(self):
        return self.process is not None and self.process.poll() is None

    def start(self):
        if self.is_connected:
            return

        env = os.environ.copy()
        env.update(self.config.env)

        self.process = subprocess.Popen(
            [self.config.command, *self.config.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )

        self.stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self.stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self.stdout_thread.start()
        self.stderr_thread.start()
        self.initialize()

    def initialize(self):
        result = self.send_request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {
                    "name": "chat-res",
                    "version": "0.1.0",
                },
            },
        )

        self.server_info = result.get("serverInfo", {})
        self.capabilities = result.get("capabilities", {})
        self.send_notification("notifications/initialized")
        return result

    def list_tools(self):
        all_tools = []
        cursor = None

        while True:
            params = {}
            if cursor:
                params["cursor"] = cursor

            result = self.send_request("tools/list", params)
            all_tools.extend(result.get("tools", []))
            cursor = result.get("nextCursor")
            if not cursor:
                break

        return all_tools

    def call_tool(self, tool_name, arguments=None):
        return self.send_request(
            "tools/call",
            {
                "name": tool_name,
                "arguments": arguments or {},
            },
        )

    def send_notification(self, method, params=None):
        self._write_message({
            "jsonrpc": "2.0",
            "method": method,
            "params": params or {},
        })

    def send_request(self, method, params=None, timeout=None):
        if not self.is_connected:
            raise RuntimeError(f"MCP server '{self.config.name}' is not connected.")

        request_id = next(self.request_id_counter)
        result_queue = queue.Queue(maxsize=1)

        with self.pending_lock:
            self.pending_requests[request_id] = result_queue

        self._write_message({
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params or {},
        })

        wait_timeout = timeout or self.config.timeout_seconds

        try:
            response = result_queue.get(timeout=wait_timeout)
        except queue.Empty as exc:
            raise TimeoutError(f"MCP request timed out: {method}") from exc
        finally:
            with self.pending_lock:
                self.pending_requests.pop(request_id, None)

        if "error" in response:
            raise RuntimeError(f"MCP error for {method}: {response['error']}")

        return response.get("result", {})

    def close(self):
        if self.process is None:
            return

        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()

        self.process = None

    def _write_message(self, message):
        if self.process is None or self.process.stdin is None:
            raise RuntimeError(f"MCP server '{self.config.name}' is not available.")

        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def _read_stdout(self):
        if self.process is None or self.process.stdout is None:
            return

        for line in self.process.stdout:
            line = line.strip()
            if not line:
                continue

            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                self.stderr_lines.append(f"Invalid JSON from stdout: {line}")
                continue

            response_id = message.get("id")
            if response_id is None:
                continue

            with self.pending_lock:
                result_queue = self.pending_requests.get(response_id)

            if result_queue is not None:
                result_queue.put(message)

    def _read_stderr(self):
        if self.process is None or self.process.stderr is None:
            return

        for line in self.process.stderr:
            text = line.rstrip()
            if text:
                self.stderr_lines.append(text)
