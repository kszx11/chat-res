import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

import openai
from chat_base import ChatBase


class ResponsesChat(ChatBase):
    TOOL_TIMEOUT_SECONDS = 30

    def __init__(self):
        self.response_store = True
        self.system_logs_enabled = False
        self.response_mode = "chat"
        self.response_schema = None
        self.response_schema_name = "custom_schema"
        self.expose_mcp_tools_to_model = True
        self.pending_attachments = []
        self.last_response_id = None
        self.last_turn_input_items = None
        self.last_turn_previous_response_id = None
        self.last_turn_message_start_index = 0
        self.last_response_meta = {}
        self._mcp_tool_name_map = {}
        super().__init__()
        self.ensure_responses_api_support()

    def ensure_responses_api_support(self):
        if hasattr(self.client, "responses"):
            return

        raise RuntimeError(
            "The installed openai package does not support the Responses API. "
            f"Installed version: {openai.__version__}. "
            "Upgrade the SDK to a newer 1.x release, such as the version in requirements.txt."
        )

    def _sync_last_response_id_from_messages(self):
        self.last_response_id = None
        for message in reversed(self.messages):
            if message.get("role") == "assistant" and message.get("response_id"):
                self.last_response_id = message.get("response_id")
                return

    def set_messages(self, messages):
        super().set_messages(messages)
        self._sync_last_response_id_from_messages()

    @staticmethod
    def stringify_tool_output(tool_output):
        if isinstance(tool_output, str):
            return tool_output

        return json.dumps(tool_output)

    def get_mode_schema(self):
        if self.response_mode == "extract":
            return {
                "name": "extract_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string"},
                        "key_points": {"type": "array", "items": {"type": "string"}},
                        "action_items": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["summary", "key_points", "action_items"],
                    "additionalProperties": False,
                }
            }

        if self.response_mode == "plan":
            return {
                "name": "plan_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "goal": {"type": "string"},
                        "steps": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "task": {"type": "string"},
                                    "owner": {"type": "string"},
                                    "status": {"type": "string"},
                                },
                                "required": ["id", "task", "owner", "status"],
                                "additionalProperties": False,
                            },
                        },
                        "risks": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["goal", "steps", "risks"],
                    "additionalProperties": False,
                }
            }

        if self.response_mode != "chat" and self.response_schema:
            return {
                "name": self.response_schema_name,
                "schema": self.response_schema,
            }

        return None

    def log_system(self, statement, output=None):
        if self.system_logs_enabled:
            self.log_out(statement, output)

    def _sanitize_tool_name_part(self, value):
        return "".join(char if (char.isalnum() or char == "_") else "_" for char in value)

    def _build_mcp_tools(self):
        self._mcp_tool_name_map = {}
        if not self.expose_mcp_tools_to_model:
            return []

        response_tools = []
        try:
            mcp_tools = self.mcp_manager.list_tools()
        except Exception:
            return response_tools

        for tool in mcp_tools:
            server_name = self._sanitize_tool_name_part(tool.server_name)
            tool_name = self._sanitize_tool_name_part(tool.name)
            mapped_name = f"mcp__{server_name}__{tool_name}"
            self._mcp_tool_name_map[mapped_name] = (tool.server_name, tool.name)
            response_tools.append(
                {
                    "type": "function",
                    "name": mapped_name,
                    "description": tool.description or tool.title or "",
                    "parameters": tool.input_schema or {"type": "object", "properties": {}},
                    "strict": False,
                }
            )

        return response_tools

    def build_response_tools(self):
        response_tools = []

        for function in self.use_functions:
            response_tools.append(
                {
                    "type": "function",
                    "name": function["name"],
                    "description": function.get("description", ""),
                    "parameters": function.get("parameters", {"type": "object", "properties": {}}),
                    "strict": False,
                }
            )

        return response_tools + self._build_mcp_tools()

    def build_response_input(self):
        response_input = []

        for message in self.messages:
            role = message.get("role")
            if role not in {"system", "user", "assistant"}:
                continue

            response_input.append(
                {
                    "role": role,
                    "content": message.get("content", ""),
                }
            )

        return response_input

    def build_chained_input(self):
        if not self.messages:
            return []

        latest_message = self.messages[-1]
        if latest_message.get("role") != "user":
            return []

        return [
            {
                "role": "user",
                "content": latest_message.get("content", ""),
            }
        ]

    def execute_response_function_call(self, function_call):
        function_name = function_call["name"]
        self.log_system(f"\nSystem: Tool started: {function_name}\n")
        function_to_call = self.get_function_handlers().get(function_name)
        is_mcp_tool = function_name in self._mcp_tool_name_map
        function_args = self.parse_function_call_arguments(function_call.get("arguments", ""))
        self.log_system(f"System: Tool args: {json.dumps(function_args)}\n")

        start_time = time.monotonic()

        if function_to_call is None and not is_mcp_tool:
            duration_ms = round((time.monotonic() - start_time) * 1000)
            self.log_system(f"System: Tool failed: {function_name} ({duration_ms} ms)\n")
            return {
                "call_id": function_call["call_id"],
                "output": self.stringify_tool_output(
                    {
                        "ok": False,
                        "error": "Did not find a function that we can call.",
                        "duration_ms": duration_ms,
                    }
                ),
            }

        def call_target():
            if is_mcp_tool:
                server_name, tool_name = self._mcp_tool_name_map[function_name]
                return self.mcp_manager.call_tool(server_name, tool_name, function_args)

            return function_to_call(function_args)

        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(call_target)
                function_response = future.result(timeout=self.TOOL_TIMEOUT_SECONDS)
            duration_ms = round((time.monotonic() - start_time) * 1000)
            self.log_system(f"System: Tool completed: {function_name} ({duration_ms} ms)\n")
            tool_payload = {
                "ok": True,
                "data": function_response,
                "duration_ms": duration_ms,
            }
        except FuturesTimeoutError:
            duration_ms = round((time.monotonic() - start_time) * 1000)
            self.log_system(f"System: Tool failed: {function_name} timed out ({duration_ms} ms)\n")
            tool_payload = {
                "ok": False,
                "error": f"Tool timed out after {self.TOOL_TIMEOUT_SECONDS} seconds.",
                "duration_ms": duration_ms,
            }
        except Exception as err:
            duration_ms = round((time.monotonic() - start_time) * 1000)
            self.log_system(f"System: Tool failed: {function_name} ({duration_ms} ms)\n")
            tool_payload = {
                "ok": False,
                "error": str(err),
                "duration_ms": duration_ms,
            }

        return {
            "call_id": function_call["call_id"],
            "output": self.stringify_tool_output(tool_payload),
        }

    def _build_input_text_item(self, text):
        return {"type": "input_text", "text": text}

    def _upload_attachment(self, attachment):
        with open(attachment["path"], "rb") as infile:
            uploaded = self.client.files.create(file=infile, purpose="assistants")
        return uploaded.id

    def _build_pending_attachment_items(self):
        content_items = []

        for attachment in self.pending_attachments:
            file_id = self._upload_attachment(attachment)
            if attachment["kind"] == "image":
                content_items.append({"type": "input_image", "file_id": file_id})
            else:
                content_items.append({"type": "input_file", "file_id": file_id})

        self.pending_attachments = []
        return content_items

    def _build_user_content(self, question):
        text_items = [self._build_input_text_item(question)]
        attachment_items = self._build_pending_attachment_items()
        all_items = text_items + attachment_items
        if len(all_items) == 1 and all_items[0]["type"] == "input_text":
            return question
        return all_items

    def ask_openai(self, question, output=None):
        json_file_contents = ''

        if "[json]" in question.lower():
            json_file_contents = self.open_file("json.json")
            question = question.replace("[json]", str(json_file_contents))

        user_content = self._build_user_content(question)
        self.append_message("user", user_content)
        return self.stream_assistant_response(output, show_prompt=True)

    def _extract_schema_set_path(self, stripped_command):
        lower = stripped_command.lower()
        prefix = "/schema set "
        if lower.startswith(prefix):
            return stripped_command[len(prefix):].strip()
        return None

    def queue_attachment_command(self, path, kind, output=None):
        if not path:
            self.log_out("Attachment path is required.\n", output)
            return True

        absolute_path = os.path.abspath(path)
        if not os.path.isfile(absolute_path):
            self.log_out(f"File not found: {absolute_path}\n", output)
            return True

        self.pending_attachments.append({"kind": kind, "path": absolute_path})
        self.log_out(f"Queued {kind} attachment: {absolute_path}\n", output)
        return True

    def set_mode_command(self, mode_name, output=None):
        allowed_modes = {"chat", "extract", "plan"}
        normalized_mode = mode_name.strip().lower()
        if normalized_mode not in allowed_modes:
            self.log_out("Mode must be one of: chat, extract, plan.\n", output)
            return True

        self.response_mode = normalized_mode
        if normalized_mode in {"extract", "plan"}:
            self.response_schema = None
        self.log_out(f"Responses mode set to: {normalized_mode}\n", output)
        return True

    def show_schema_command(self, output=None):
        schema_config = self.get_mode_schema()
        if not schema_config:
            self.log_out("No active schema (mode is chat).\n", output)
            return True

        self.log_out(json.dumps(schema_config, indent=2) + "\n", output)
        return True

    def set_schema_file_command(self, schema_path, output=None):
        if not schema_path:
            self.log_out("Usage: /schema set <path-to-json-schema>\n", output)
            return True

        absolute_path = os.path.abspath(schema_path)
        if not os.path.isfile(absolute_path):
            self.log_out(f"Schema file not found: {absolute_path}\n", output)
            return True

        try:
            with open(absolute_path, "r", encoding="utf-8") as infile:
                schema = json.load(infile)
        except Exception as err:
            self.log_out(f"Unable to parse schema file: {err}\n", output)
            return True

        if not isinstance(schema, dict):
            self.log_out("Schema JSON must be an object.\n", output)
            return True

        self.response_mode = "extract"
        self.response_schema = schema
        self.response_schema_name = os.path.splitext(os.path.basename(absolute_path))[0] or "custom_schema"
        self.log_out(
            f"Loaded schema from {absolute_path}. Mode set to extract.\n",
            output
        )
        return True

    def show_last_response_command(self, output=None):
        if not self.last_response_meta:
            self.log_out("No Responses API metadata available yet.\n", output)
            return True

        summary = {
            "response_id": self.last_response_meta.get("response_id"),
            "previous_response_id": self.last_response_meta.get("previous_response_id"),
            "mode": self.last_response_meta.get("mode"),
            "duration_ms": self.last_response_meta.get("duration_ms"),
            "events_seen": self.last_response_meta.get("events_seen", []),
            "tool_calls": self.last_response_meta.get("tool_calls", []),
            "error": self.last_response_meta.get("error"),
        }
        self.log_out(json.dumps(summary, indent=2) + "\n", output)
        return True

    def show_last_events_command(self, output=None):
        if not self.last_response_meta:
            self.log_out("No Responses API metadata available yet.\n", output)
            return True

        events_seen = self.last_response_meta.get("events_seen", [])
        if not events_seen:
            self.log_out("No events captured for the last turn.\n", output)
            return True

        for event_name in events_seen:
            self.log_out(f"{event_name}\n", output)
        return True

    def continue_command(self, output=None):
        if not self.last_response_id:
            self.log_out("No response to continue from.\n", output)
            return True

        self.append_message("user", "Please continue.")
        self.last_turn_message_start_index = len(self.messages) - 1
        self.last_turn_previous_response_id = self.last_response_id
        self.last_turn_input_items = [{"role": "user", "content": "Please continue."}]
        return self._run_response_turn(
            input_items=self.last_turn_input_items,
            output=output,
            tools=self.build_response_tools(),
            previous_response_id=self.last_response_id,
        )

    def retry_last_command(self, output=None):
        if not self.last_turn_input_items:
            self.log_out("No turn available to retry.\n", output)
            return True

        if len(self.messages) > self.last_turn_message_start_index:
            self.set_messages(self.messages[:self.last_turn_message_start_index])

        return self._run_response_turn(
            input_items=self.last_turn_input_items,
            output=output,
            tools=self.build_response_tools(),
            previous_response_id=self.last_turn_previous_response_id,
        )

    def toggle_mcp_model_tools_command(self, enabled, output=None):
        self.expose_mcp_tools_to_model = enabled
        status = "on" if enabled else "off"
        self.log_out(f"MCP model tool exposure is now {status}.\n", output)
        return True

    def toggle_system_logs_command(self, enabled, output=None):
        self.system_logs_enabled = enabled
        status = "on" if enabled else "off"
        self.log_out(f"System logs are now {status}.\n", output)
        return True

    def get_command_handlers(self, output=None):
        handlers = super().get_command_handlers(output)
        handlers.update(
            {
                "mode chat": lambda: self.set_mode_command("chat", output),
                "mode extract": lambda: self.set_mode_command("extract", output),
                "mode plan": lambda: self.set_mode_command("plan", output),
                "schema show": lambda: self.show_schema_command(output),
                "show last response": lambda: self.show_last_response_command(output),
                "show last events": lambda: self.show_last_events_command(output),
                "continue": lambda: self.continue_command(output),
                "retry last": lambda: self.retry_last_command(output),
                "mcp-tools on": lambda: self.toggle_mcp_model_tools_command(True, output),
                "mcp-tools off": lambda: self.toggle_mcp_model_tools_command(False, output),
                "system-logs on": lambda: self.toggle_system_logs_command(True, output),
                "system-logs off": lambda: self.toggle_system_logs_command(False, output),
            }
        )
        return handlers

    def show_help_command(self, output=None):
        super().show_help_command(output)
        self.log_out("/attach <path>\n", output)
        self.log_out("/image <path>\n", output)
        self.log_out("/mode chat | /mode extract | /mode plan\n", output)
        self.log_out("/schema show\n", output)
        self.log_out("/schema set <path-to-json-schema>\n", output)
        self.log_out("/show last response\n", output)
        self.log_out("/show last events\n", output)
        self.log_out("/continue\n", output)
        self.log_out("/retry last\n", output)
        self.log_out("/mcp-tools on | /mcp-tools off\n", output)
        self.log_out("/system-logs on | /system-logs off\n", output)
        return True

    def command(self, command, output=None):
        stripped_command = command.strip()
        if not stripped_command.startswith("/"):
            return False

        schema_path = self._extract_schema_set_path(stripped_command)
        if schema_path is not None:
            return self.set_schema_file_command(schema_path, output)

        lower_command = stripped_command.lower()
        if lower_command.startswith("/attach "):
            return self.queue_attachment_command(stripped_command[8:].strip(), "file", output)
        if lower_command.startswith("/image "):
            return self.queue_attachment_command(stripped_command[7:].strip(), "image", output)

        return super().command(command, output)

    def stream_assistant_response(self, output=None, show_prompt=False):
        self.trim_messages_to_fit_context(output)

        if show_prompt:
            self.log_out(self.generate_prompt_string(self.prompt_computer_name), output)

        if self.last_response_id:
            input_items = self.build_chained_input()
            previous_response_id = self.last_response_id
        else:
            input_items = self.build_response_input()
            previous_response_id = None

        self.last_turn_input_items = input_items
        self.last_turn_previous_response_id = previous_response_id
        self.last_turn_message_start_index = max(len(self.messages) - 1, 0)
        return self._run_response_turn(
            input_items=input_items,
            output=output,
            tools=self.build_response_tools(),
            previous_response_id=previous_response_id,
        )

    def _run_response_turn(self, input_items, output=None, tools=None, previous_response_id=None):
        answer = ""
        response_id = previous_response_id
        function_calls = {}
        event_types_seen = []
        turn_started = time.monotonic()
        error_text = None

        request_args = {
            "model": self.use_model,
            "input": input_items,
            "stream": True,
            "store": self.response_store,
        }

        schema_config = self.get_mode_schema()
        if schema_config:
            request_args["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": schema_config["name"],
                    "schema": schema_config["schema"],
                    "strict": True,
                }
            }

        if tools:
            request_args["tools"] = tools

        if previous_response_id:
            request_args["previous_response_id"] = previous_response_id

        try:
            stream = self.client.responses.create(**request_args)

            for event in stream:
                event_type = getattr(event, "type", "")
                if event_type:
                    event_types_seen.append(event_type)

                if event_type == "response.created":
                    response_id = getattr(event.response, "id", response_id)
                    if response_id:
                        self.log_system(f"\nSystem: Response ID: {response_id}\n", output)
                elif event_type == "response.output_text.delta":
                    delta = getattr(event, "delta", "")
                    if delta:
                        answer += delta
                        self.log_out(delta, output)
                elif event_type == "response.output_item.added":
                    item = getattr(event, "item", None)
                    if item and getattr(item, "type", None) == "function_call":
                        function_calls[getattr(item, "id", f"call-{len(function_calls)}")] = {
                            "item_id": getattr(item, "id", ""),
                            "call_id": getattr(item, "call_id", ""),
                            "name": getattr(item, "name", ""),
                            "arguments": getattr(item, "arguments", "") or "",
                        }
                elif event_type == "response.function_call_arguments.delta":
                    item_id = getattr(event, "item_id", "")
                    if item_id in function_calls:
                        function_calls[item_id]["arguments"] += getattr(event, "delta", "")
                elif event_type == "response.function_call_arguments.done":
                    item_id = getattr(event, "item_id", "")
                    function_calls[item_id] = {
                        "item_id": item_id,
                        "call_id": getattr(event, "call_id", ""),
                        "name": getattr(event, "name", ""),
                        "arguments": getattr(event, "arguments", "") or "",
                    }
                elif event_type == "error":
                    error = getattr(event, "error", None)
                    error_text = error.message if error else "Unknown Responses API streaming error"
                    raise RuntimeError(error_text)
                elif event_type in {"response.completed", "response.done"}:
                    self.log_system("\nSystem: Response completed.\n", output)
                elif event_type in {"response.failed", "response.error"}:
                    self.log_system("\nSystem: Response failed.\n", output)

            if function_calls:
                if not response_id:
                    raise RuntimeError("Responses API did not return a response ID for function follow-up.")

                tool_outputs = [
                    {
                        "type": "function_call_output",
                        "call_id": function_call["call_id"],
                        "output": function_call_output["output"],
                    }
                    for function_call in function_calls.values()
                    for function_call_output in [self.execute_response_function_call(function_call)]
                ]

                self.last_response_meta = {
                    "response_id": response_id,
                    "previous_response_id": previous_response_id,
                    "mode": self.response_mode,
                    "duration_ms": round((time.monotonic() - turn_started) * 1000),
                    "events_seen": event_types_seen,
                    "tool_calls": [call["name"] for call in function_calls.values()],
                    "error": error_text,
                }
                return self._run_response_turn(
                    input_items=tool_outputs,
                    output=output,
                    tools=tools,
                    previous_response_id=response_id,
                )

            if self.response_mode != "chat":
                try:
                    json.loads(answer)
                except Exception:
                    self.log_system(
                        "\nSystem: Structured mode expected valid JSON output, but parsing failed.\n",
                        output,
                    )

            if answer:
                appended = self.append_message("assistant", answer)
                if response_id:
                    appended["response_id"] = response_id
                    self.last_response_id = response_id

            self.last_response_meta = {
                "response_id": response_id,
                "previous_response_id": previous_response_id,
                "mode": self.response_mode,
                "duration_ms": round((time.monotonic() - turn_started) * 1000),
                "events_seen": event_types_seen,
                "tool_calls": [call["name"] for call in function_calls.values()],
                "error": error_text,
            }
            self.log_out("\n", output)
            self.save_default_conversation_if_enabled()

        except Exception as err:
            error_text = str(err)
            self.last_response_meta = {
                "response_id": response_id,
                "previous_response_id": previous_response_id,
                "mode": self.response_mode,
                "duration_ms": round((time.monotonic() - turn_started) * 1000),
                "events_seen": event_types_seen,
                "tool_calls": [call.get("name", "") for call in function_calls.values()],
                "error": error_text,
            }
            print("An exception error occurred while calling OpenAI Responses API.")
            print(f"{err=}, {type(err)=}")

        return self.messages[-1]["content"] if self.messages else ""


def main():
    first_parameter = 1
    question = ''

    for word in sys.argv[first_parameter:]:
        question += ' ' + word

    ResponsesChat().run(question.strip())


if __name__ == '__main__':
    main()
