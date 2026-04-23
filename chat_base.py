import copy
import datetime
import json
import os
import sys
import openai
import tiktoken
from openai import OpenAI

from openai_models import models
from mcp_manager import McpManager

FIRST = 0
LAST = -1
CHAT_CONFIG_FILENAME = 'chat_config.json'
MCP_CONFIG_FILENAME = 'mcp_config.json'

green = "\033[1;32m"
yellow = "\033[1;33m"
blue = "\033[1;34m"
reset = "\033[0m"
white = "\033[37m"

work_functions = []
home_functions = []

class ChatBase:
    file_directory = os.path.dirname(os.path.realpath(__file__))
    conversation_extension = '.conversation'
    default_file = 'default'
    prompt_username = 'Human'
    prompt_computer_name = 'ChatGPT'
    auto_save_load_conversation = False
    token_elbow_room = 500
    max_token_limit_protect = True
    stream_response = True

    # https://github.com/openai/openai-cookbook/blob/main/examples/How_to_call_functions_with_chat_models.ipynb
    use_functions = home_functions

    def __init__(self):
        self.client = OpenAI()
        self.chat_prompt = "default"
        self.fresh_messages = []
        self.messages = copy.deepcopy(self.fresh_messages)
        self.show_token_info = False
        self.total_tokens = 0  # This is recalculated after each call
        self.prompts_filename = 'prompts.json'
        self.prompts = []
        self.clip = ''
        self.function_handlers = {}
        self.mcp_manager = McpManager(os.path.join(self.file_directory, MCP_CONFIG_FILENAME))
        self.load_config_settings()

    def get_default_conversation_filename(self):
        if self.default_file.endswith(self.conversation_extension):
            return self.default_file

        return self.default_file + self.conversation_extension

    def get_conversation_filename(self, filename):
        if filename.endswith(self.conversation_extension):
            return filename

        return filename + self.conversation_extension

    @staticmethod
    def print_help():
        print("Commands must start with /. Commands are: ")
        print('/')
        print('/paste')
        print('<<<  (start multiline paste)')
        print('/end or >>>  (end multiline paste)')
        print('/list | /list conversations')
        print('/models')
        print('/list-gpt-models')
        print('/mcp-servers')
        print('/mcp-connect')
        print('/mcp-disconnect')
        print('/mcp-tools')
        print('/mcp-call')
        print('/load')
        print('/load file | /load from a file | /load conversation')
        print('/save to a file | /save conversation to a file')
        print('/save | /save conversation')
        print('/auto save off | /set auto save to off')
        print('/set show tokens to false')
        print('/set show tokens to true')
        print('/set model')
        print('/set prompt | /set chat prompt')
        print('/show prompt')
        print('/show token info off')
        print('/show token info on')
        print('/add system prompt')
        print('/select prompt')
        print('/quit | /exit | /stop')
        print('/show | /show messages | /show conversation')
        print('/clear | /reset | /new chat | /new conversation')
        print('/clear history')
        print('/tokens')

    @staticmethod
    def filter_dict_array_by_key_value(dict_array, key, value):
        """
        Filters a list of dictionaries by a specific key-value pair.
        :param dict_array: list of dictionaries
        :param key: string representing the key to filter by
        :param value: any type representing the value to filter by
        :return: a list of dictionaries that have the provided key-value pair
        """
        return [d for d in dict_array if d.get(key) == value]

    @staticmethod
    def date_stamp():
        current_datetime = datetime.datetime.now()
        formatted_datetime = current_datetime.strftime("%A, %B %d, %Y")
        return formatted_datetime

    @staticmethod
    def time_stamp():
        current_datetime = datetime.datetime.now()
        formatted_datetime = current_datetime.strftime("%H:%M:%S")
        return formatted_datetime

    @staticmethod
    def date_and_time_stamp():
        current_datetime = datetime.datetime.now()
        formatted_datetime = current_datetime.strftime("%A, %B %d, %Y %H:%M:%S")
        return formatted_datetime

    def open_file(self, filename):
        data = None
        if os.path.isfile(self.file_directory + os.path.sep + filename):
            with open(self.file_directory + os.path.sep + filename, 'r') as openfile:
                data = json.load(openfile)
                openfile.close()

        return data

    def save_file(self, data, filename):
        with open(self.file_directory + os.path.sep + filename, "w") as outfile:
            json.dump(data, outfile)
            outfile.close()

    def save_pretty_file(self, data, filename):
        with open(self.file_directory + os.path.sep + filename, "w") as outfile:
            json.dump(data, outfile, indent=2)
            outfile.write("\n")
            outfile.close()

    def print_token_info(self, response):
        print(f"[Prompt tokens    : {str(response.usage.prompt_tokens)}]")
        print(f"[Completion tokens: {str(response.usage.completion_tokens)}]")
        print(f"[Total tokens     : {str(self.total_tokens)}]")
        print(f"[Cost             : ${str('{:.6f}'.format(round((response.usage.total_tokens/1000) * 0.002, 6)))} USD]")

    def load_config_settings(self):
        config = dict(self.open_file(CHAT_CONFIG_FILENAME))

        if len(config) > 1:
            self.conversation_extension = config['conversation_extension']
            self.default_file = config['default_file']
            self.prompt_username = config['prompt_username']
            self.prompt_computer_name = config['prompt_computer_name']
            self.auto_save_load_conversation = config['auto_save_load_conversation']
            self.set_model(config['use_model'])
            self.prompts_filename = config['prompts_filename']
            self.prompts = list(self.open_file(self.prompts_filename))
            self.show_token_info = config['show_token_info']

    def save_config_settings(self):
        config = {
            'conversation_extension': self.conversation_extension,
            'default_file': self.default_file,
            'prompt_username': self.prompt_username,
            'prompt_computer_name': self.prompt_computer_name,
            'auto_save_load_conversation': self.auto_save_load_conversation,
            'use_model': self.use_model,
            'prompts_filename': self.prompts_filename,
            'show_token_info': self.show_token_info,
        }
        self.save_pretty_file(config, CHAT_CONFIG_FILENAME)

    def get_selectable_gpt_models(self):
        remote_models = sorted(
            model.id for model in self.client.models.list().data
            if model.id.startswith("gpt")
        )

        configured_remote_models = [model_name for model_name in remote_models if model_name in models]
        unconfigured_remote_models = [model_name for model_name in remote_models if model_name not in models]

        return configured_remote_models + unconfigured_remote_models

    def prompt_for_model_selection(self, output=None):
        try:
            selectable_models = self.get_selectable_gpt_models()
        except Exception as err:
            self.log_out(f"Unable to load models from OpenAI: {err}\n", output)
            return False

        if not selectable_models:
            self.log_out("No GPT models were returned for this account.\n", output)
            return False

        self.log_out("Available GPT models:\n", output)
        for index, model_name in enumerate(selectable_models, start=1):
            current_indicator = " (current)" if model_name == self.use_model else ""
            configured_indicator = "" if model_name in models else " [unconfigured]"
            self.log_out(f"{index}. {model_name}{current_indicator}{configured_indicator}\n", output)

        selection = input("Select model number (blank to cancel): ").strip()
        if not selection:
            self.log_out("Model selection cancelled.\n", output)
            return True

        if not selection.isdigit():
            self.log_out("Invalid selection. Enter a model number.\n", output)
            return True

        model_index = int(selection) - 1
        if model_index < 0 or model_index >= len(selectable_models):
            self.log_out("Invalid selection. Enter a listed model number.\n", output)
            return True

        selected_model = selectable_models[model_index]
        self.set_model(selected_model)
        self.save_config_settings()
        self.log_out(f"Switched to use {selected_model} and saved it to {CHAT_CONFIG_FILENAME}\n", output)
        return True

    def list_gpt_models(self, output=None):
        try:
            selectable_models = self.get_selectable_gpt_models()
        except Exception as err:
            self.log_out(f"Unable to load models from OpenAI: {err}\n", output)
            return False

        if not selectable_models:
            self.log_out("No GPT models were returned for this account.\n", output)
            return True

        for model_name in selectable_models:
            self.log_out(f"{model_name}\n", output)

        return True

    def set_model(self, model_name):
        self.use_model = model_name

        if model_name in models:
            self.model_token_limit = models[model_name]['max_tokens']
            self.model_cost_input = models[model_name]['cost_input']
            self.model_cost_output = models[model_name]['cost_output']
        else:
            self.model_token_limit = 0
            self.model_cost_input = 0
            self.model_cost_output = 0

        self.refresh_token_state()

    def refresh_token_state(self):
        self.total_tokens = self.get_current_context_tokens()
        return self.total_tokens

    def set_messages(self, messages):
        self.messages = copy.deepcopy(messages) if messages is not None else []
        self.refresh_token_state()

    def append_message(self, role, content, name=None):
        message = {"role": role, "content": content}
        if name is not None:
            message["name"] = name

        self.messages.append(message)
        self.refresh_token_state()
        return message

    def get_current_context_tokens(self, messages=None):
        messages = self.messages if messages is None else messages
        return self.num_tokens_from_messages(messages=messages, model=self.use_model)

    def get_context_budget(self):
        if not self.model_token_limit:
            return 0

        return max(self.model_token_limit - self.token_elbow_room, 0)

    def get_context_usage_string(self, messages=None):
        current_tokens = self.get_current_context_tokens(messages)

        if self.model_token_limit:
            return f"{current_tokens}/{self.model_token_limit}"

        return f"{current_tokens}/unknown"

    def find_oldest_trimmable_message_index(self):
        for index, message in enumerate(self.messages[:-1]):
            if message.get("role") != "system":
                return index

        return None

    def trim_messages_to_fit_context(self, output=None):
        if not self.max_token_limit_protect or not self.model_token_limit:
            return 0

        budget = self.get_context_budget()
        if budget <= 0:
            return 0

        trimmed_messages = 0

        while self.get_current_context_tokens() > budget:
            trim_index = self.find_oldest_trimmable_message_index()
            if trim_index is None:
                break

            del self.messages[trim_index]
            trimmed_messages += 1

        self.refresh_token_state()

        if trimmed_messages:
            self.log_out(
                f"System: Trimmed {trimmed_messages} old message(s) to fit the context window.\n",
                output
            )

        if self.total_tokens > budget:
            self.log_out(
                "System: Context is still over budget after trimming old messages.\n",
                output
            )

        return trimmed_messages

    def log_out(self, statement, output=None):
        if output:
            output(statement)
        else:
            sys.stdout.write(statement)

    def get_function_handlers(self):
        if not self.function_handlers:
            self.function_handlers = {
                "date_and_time_stamp": lambda args: self.date_and_time_stamp(),
                "date_stamp": lambda args: self.date_stamp(),
                "time_stamp": lambda args: self.time_stamp(),
            }

        return self.function_handlers

    @staticmethod
    def parse_function_call_arguments(arguments):
        if not arguments:
            return {}

        try:
            parsed_arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return {}

        return parsed_arguments if isinstance(parsed_arguments, dict) else {}

    def save_default_conversation_if_enabled(self):
        if self.auto_save_load_conversation:
            self.save_file(self.messages, self.default_file)

    def handle_function_call(self, func_call):
        available_functions = self.get_function_handlers()
        function_name = func_call["name"]
        function_to_call = available_functions.get(function_name)

        if function_to_call is None:
            self.append_message("function", {"error": "Did not find a function that we can call."}, function_name)
            return False

        function_args = self.parse_function_call_arguments(func_call["arguments"])
        function_response = function_to_call(function_args)
        self.append_message("function", function_response, function_name)
        return True

    def stream_assistant_response(self, output=None, show_prompt=False):
        raise NotImplementedError("Subclasses must implement stream_assistant_response().")

    def open_ai_chat_completion_call(self, output):
        return self.stream_assistant_response(output, show_prompt=False)

    def ask_openai(self, question, output=None):
        json_file_contents = ''

        if "[json]" in question.lower():
            json_file_contents = self.open_file("json.json")
            question = question.replace("[json]", str(json_file_contents))

        self.append_message("user", question)
        return self.stream_assistant_response(output, show_prompt=True)

    def list_conversations_command(self, output=None):
        files = os.listdir(self.file_directory)
        filtered_files = [file for file in files if file.endswith(self.conversation_extension)]
        self.log_out('Conversation(s):', output)
        for file in filtered_files:
            self.log_out(f"  {file}\n", output)
        return True

    def clip_command(self, output=None):
        def get_clipboard_linux():
            try:
                stream = os.popen('xclip -selection clipboard -o')
                clipboard_text = stream.read()
                return clipboard_text.strip()
            except Exception as e:
                print(f"Error accessing clipboard on Linux: {e}")
                return ""

        def get_clipboard_windows():
            try:
                stream = os.popen('powershell Get-Clipboard')
                clipboard_text = stream.read()
                return clipboard_text.strip()
            except Exception as e:
                print(f"Error accessing clipboard on Windows: {e}")
                return ""

        if os.name == 'nt':
            self.clip = get_clipboard_windows()
            self.ask_openai(self.clip, output)
        else:
            self.clip = get_clipboard_linux()

        return True

    def clear_screen_command(self, output=None):
        if os.name == 'nt':
            _ = os.system('cls')
        else:
            _ = os.system('clear')
        return True

    def set_functions_command(self, functions_set, message, output=None):
        self.use_functions = functions_set
        self.log_out(f"{message}\n", output)
        return True

    def switch_model_command(self, model_name, output=None):
        self.set_model(model_name)
        self.log_out(f"Switched to use {model_name}\n", output)
        return True

    def list_functions_command(self, output=None):
        self.log_out(str(json.dumps(self.use_functions, indent=4)), output)
        return True

    def add_prompt_command(self, output=None):
        add_prompt = input("Add prompt to conversation: ")
        self.append_message("user", add_prompt)
        return True

    def select_prompt_command(self, output=None):
        for counter, prompt in enumerate(self.prompts):
            self.log_out(f"{counter}: {list(prompt.keys())[0]}", output)

        index_of_prompt = input("Which prompt: ")
        if not index_of_prompt:
            return True

        prompt = self.prompts[int(index_of_prompt)]
        values = list(prompt.values())
        add_replace = input("Add User Prompt or Replace System prompt? (a/r): ")
        if add_replace == 'a':
            self.append_message("user", values[0])
        elif add_replace == 'r':
            filtered_array = self.filter_dict_array_by_key_value(self.messages, "role", "system")
            filtered_array[FIRST]['content'] = values[0]
            self.chat_prompt = list(prompt.keys())[0]
            self.refresh_token_state()
        return True

    def load_conversation_command(self, filename, output=None):
        conversation_filename = self.get_conversation_filename(filename)
        self.set_messages(self.open_file(conversation_filename))
        self.log_out(f'Conversation is loaded from {conversation_filename}', output)
        self.chat_prompt = filename
        return True

    def load_default_conversation_command(self, output=None):
        default_filename = self.get_default_conversation_filename()
        self.set_messages(self.open_file(default_filename))
        self.log_out(f'Conversation is loaded from {default_filename}', output)
        self.chat_prompt = self.default_file
        return True

    def load_named_conversation_command(self, output=None):
        filename = input("Filename (without extension): ")
        return self.load_conversation_command(filename, output)

    def save_named_conversation_command(self, output=None):
        filename = input("Filename (without extension): ")
        conversation_filename = self.get_conversation_filename(filename)
        self.save_file(self.messages, conversation_filename)
        self.log_out(f'Current conversation is saved to {conversation_filename}', output)
        return True

    def save_last_answer_command(self, output=None):
        filename = input("Filename: ")
        self.save_file(self.messages[LAST], filename)
        self.log_out(f'The last answer was saved to {filename}', output)
        return True

    def save_conversation_command(self, output=None):
        default_filename = self.get_default_conversation_filename()
        self.save_file(self.messages, default_filename)
        self.log_out(f'Current conversation is saved to {default_filename}', output)
        return True

    def clear_history_command(self, output=None):
        self.set_messages(self.fresh_messages)
        self.save_file(self.messages, self.default_file)
        self.log_out('The conversation and the conversation history file is cleared.\n', output)
        self.chat_prompt = self.default_file
        return True

    def set_auto_save_command(self, enabled, output=None):
        self.auto_save_load_conversation = enabled
        message = "Turned on auto save" if enabled else "Turned off auto save"
        self.log_out(f'{message}\n', output)
        return True

    def set_show_token_info_command(self, enabled, output=None):
        self.show_token_info = enabled
        return True

    def show_help_command(self, output=None):
        self.print_help()
        return True

    def interactive_set_model_command(self, output=None):
        self.set_model(input("Enter model to use: "))
        return True

    def show_prompt_command(self, output=None):
        filtered_array = self.filter_dict_array_by_key_value(self.messages, "role", "system")
        self.log_out(f"Current prompt: {filtered_array[FIRST]['content']}", output)
        return True

    def set_prompt_command(self, output=None):
        new_system_prompt = input("Enter chat prompt: ")
        filtered_array = self.filter_dict_array_by_key_value(self.messages, "role", "system")
        filtered_array[FIRST]['content'] = new_system_prompt
        self.chat_prompt = ''
        self.refresh_token_state()
        return True

    def exit_command(self, output=None):
        self.save_default_conversation_if_enabled()
        self.mcp_manager.disconnect_all()
        exit(0)

    def show_messages_command(self, output=None):
        for msg in self.messages:
            self.log_out(str(msg) + '\n', output)
        return True

    def reset_conversation_command(self, output=None, clear_screen=False):
        self.set_messages(self.fresh_messages)
        self.chat_prompt = 'default'
        if clear_screen:
            self.clear_screen_command(output)
        return True

    def show_tokens_command(self, output=None):
        self.refresh_token_state()
        cost = (self.total_tokens / 1000) * self.model_cost_input
        self.log_out(
            f"System: Context usage is {self.get_context_usage_string()} "
            f"with an estimated input cost of ${str('{:.6f}'.format(round(cost, 6)))} USD.\n",
            output
        )
        return True

    def list_mcp_servers_command(self, output=None):
        server_rows = self.mcp_manager.list_servers()

        if not server_rows:
            self.log_out("No MCP servers configured.\n", output)
            return True

        for server in server_rows:
            status = "connected" if server["connected"] else "disconnected"
            enabled = "enabled" if server["enabled"] else "disabled"
            auto_connect = " auto-connect" if server["auto_connect"] else ""
            args = " ".join(server["args"])
            self.log_out(
                f"{server['name']}: {status}, {enabled}{auto_connect}, "
                f"command={server['command']} {args}\n",
                output
            )
        return True

    def connect_mcp_server_command(self, output=None):
        server_name = input("MCP server name: ").strip()
        if not server_name:
            self.log_out("MCP connect cancelled.\n", output)
            return True

        try:
            client = self.mcp_manager.connect_server(server_name)
        except Exception as err:
            self.log_out(f"Unable to connect MCP server '{server_name}': {err}\n", output)
            return True

        server_info = client.server_info or {}
        server_label = server_info.get("name", server_name)
        server_version = server_info.get("version", "unknown")
        self.log_out(f"Connected to MCP server {server_label} ({server_version}).\n", output)
        return True

    def disconnect_mcp_server_command(self, output=None):
        server_name = input("MCP server name: ").strip()
        if not server_name:
            self.log_out("MCP disconnect cancelled.\n", output)
            return True

        self.mcp_manager.disconnect_server(server_name)
        self.log_out(f"Disconnected MCP server {server_name}.\n", output)
        return True

    def list_mcp_tools_command(self, output=None):
        server_name = input("MCP server name (blank for all connected): ").strip()
        server_name = server_name or None

        try:
            tools = self.mcp_manager.list_tools(server_name)
        except Exception as err:
            self.log_out(f"Unable to list MCP tools: {err}\n", output)
            return True

        if not tools:
            self.log_out("No MCP tools available.\n", output)
            return True

        for tool in tools:
            description = f" - {tool.description}" if tool.description else ""
            self.log_out(f"{tool.server_name}:{tool.name}{description}\n", output)
        return True

    def call_mcp_tool_command(self, output=None):
        server_name = input("MCP server name: ").strip()
        if not server_name:
            self.log_out("MCP tool call cancelled.\n", output)
            return True

        tool_name = input("MCP tool name: ").strip()
        if not tool_name:
            self.log_out("MCP tool call cancelled.\n", output)
            return True

        raw_arguments = input("Tool arguments as JSON (blank for {}): ").strip()
        if raw_arguments:
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError as err:
                self.log_out(f"Invalid JSON arguments: {err}\n", output)
                return True

            if not isinstance(arguments, dict):
                self.log_out("Tool arguments must be a JSON object.\n", output)
                return True
        else:
            arguments = {}

        try:
            result = self.mcp_manager.call_tool(server_name, tool_name, arguments)
        except Exception as err:
            self.log_out(f"Unable to call MCP tool '{tool_name}': {err}\n", output)
            return True

        self.log_out(json.dumps(result, indent=2) + "\n", output)
        return True

    def get_command_handlers(self, output=None):
        return {
            '': lambda: self.prompt_for_model_selection(output),
            'list': lambda: self.list_conversations_command(output),
            'list conversations': lambda: self.list_conversations_command(output),
            'list-gpt-models': lambda: self.list_gpt_models(output),
            'models': lambda: self.prompt_for_model_selection(output),
            'list models': lambda: self.prompt_for_model_selection(output),
            'mcp-servers': lambda: self.list_mcp_servers_command(output),
            'mcp-connect': lambda: self.connect_mcp_server_command(output),
            'mcp-disconnect': lambda: self.disconnect_mcp_server_command(output),
            'mcp-tools': lambda: self.list_mcp_tools_command(output),
            'mcp-call': lambda: self.call_mcp_tool_command(output),
            'clip': lambda: self.clip_command(output),
            'cls': lambda: self.clear_screen_command(output),
            'work functions': lambda: self.set_functions_command(work_functions, "Switched to use work functions", output),
            'home functions': lambda: self.set_functions_command(home_functions, "Switched to use home functions", output),
            'gpt-3': lambda: self.switch_model_command('gpt-3.5-turbo-16k', output),
            'gpt-4': lambda: self.switch_model_command('gpt-4', output),
            'gpt-5.3': lambda: self.switch_model_command('gpt-5.3-codex', output),
            'gpt-5.4': lambda: self.switch_model_command('gpt-5.4', output),
            'gpt-5.3-codex': lambda: self.switch_model_command('gpt-5.3-codex', output),
            'list functions': lambda: self.list_functions_command(output),
            'add prompt': lambda: self.add_prompt_command(output),
            'select prompt': lambda: self.select_prompt_command(output),
            'load': lambda: self.load_default_conversation_command(output),
            'load file': lambda: self.load_named_conversation_command(output),
            'load from a file': lambda: self.load_named_conversation_command(output),
            'load conversation': lambda: self.load_named_conversation_command(output),
            'save to a file': lambda: self.save_named_conversation_command(output),
            'save conversation to a file': lambda: self.save_named_conversation_command(output),
            'save last answer to a file': lambda: self.save_last_answer_command(output),
            'save': lambda: self.save_conversation_command(output),
            'save conversation': lambda: self.save_conversation_command(output),
            'clear history': lambda: self.clear_history_command(output),
            'set auto save to off': lambda: self.set_auto_save_command(False, output),
            'auto save off': lambda: self.set_auto_save_command(False, output),
            'show token info off': lambda: self.set_show_token_info_command(False, output),
            'show token info on': lambda: self.set_show_token_info_command(True, output),
            'help': lambda: self.show_help_command(output),
            'show commands': lambda: self.show_help_command(output),
            'set show tokens to false': lambda: self.set_show_token_info_command(False, output),
            'set show tokens to true': lambda: self.set_show_token_info_command(True, output),
            'set model': lambda: self.interactive_set_model_command(output),
            'show prompt': lambda: self.show_prompt_command(output),
            'set prompt': lambda: self.set_prompt_command(output),
            'set chat prompt': lambda: self.set_prompt_command(output),
            'quit': lambda: self.exit_command(output),
            'exit': lambda: self.exit_command(output),
            'stop': lambda: self.exit_command(output),
            'show': lambda: self.show_messages_command(output),
            'show messages': lambda: self.show_messages_command(output),
            'show conversation': lambda: self.show_messages_command(output),
            'clear': lambda: self.reset_conversation_command(output),
            'new': lambda: self.reset_conversation_command(output),
            'reset': lambda: self.reset_conversation_command(output),
            'new chat': lambda: self.reset_conversation_command(output),
            'new conversation': lambda: self.reset_conversation_command(output),
            'cc': lambda: self.reset_conversation_command(output, clear_screen=True),
            'tokens': lambda: self.show_tokens_command(output),
        }

    def command(self, command, output=None):
        stripped_command = command.strip()

        if not stripped_command.startswith('/'):
            return False

        question_lower = stripped_command[1:].lower().strip()
        handler = self.get_command_handlers(output).get(question_lower)
        if handler is None:
            self.log_out(f"Unknown command: {stripped_command}\n", output)
            return True

        return handler()

    def num_tokens_from_messages(self, messages, model="gpt-4o"):
        """Return the number of tokens used by a list of messages."""
        encoding = None

        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            for fallback_encoding in ("o200k_base", "cl100k_base"):
                try:
                    encoding = tiktoken.get_encoding(fallback_encoding)
                    break
                except Exception:
                    encoding = None
        except Exception:
            encoding = None

        if model in models:
            tokens_per_message = 3
            tokens_per_name = 1

        elif "gpt-4" in model:
            print("Warning: gpt-4 may update over time. Returning num tokens assuming gpt-4-1106-preview.")
            return self.num_tokens_from_messages(messages, model="gpt-4o")
        else:
            raise NotImplementedError(
                f"""num_tokens_from_messages() is not implemented for model {model}. See https://github.com/openai/openai-python/blob/main/chatml.md for information on how messages are converted to tokens."""
            )

        def count_text_tokens(text):
            if not text:
                return 0
            if encoding is not None:
                return len(encoding.encode(text))

            # Rough local fallback when the tokenizer data is unavailable.
            return max(1, (len(text) + 3) // 4)

        def count_value_tokens(value):
            if value is None:
                return 0
            if isinstance(value, str):
                return count_text_tokens(value)
            if isinstance(value, (int, float, bool)):
                return count_text_tokens(str(value))
            if isinstance(value, list):
                return sum(count_value_tokens(item) for item in value)
            if isinstance(value, dict):
                return sum(
                    count_text_tokens(str(key)) + count_value_tokens(item_value)
                    for key, item_value in value.items()
                )

            return count_text_tokens(str(value))

        num_tokens = 0
        for message in messages:
            num_tokens += tokens_per_message
            for key, value in message.items():
                num_tokens += count_value_tokens(value)
                if key == "name":
                    num_tokens += tokens_per_name
        num_tokens += 3  # every reply is primed with <|start|>assistant<|message|>
        return num_tokens

    def num_tokens_from_string(self, string: str, encoding_name="cl100k_base") -> int:
        """Returns the number of tokens in a text string."""
        encoding = tiktoken.get_encoding(encoding_name)
        num_tokens = len(encoding.encode(string))
        return num_tokens

    def chat(self, statement, output=None):
        if statement:
            if not self.command(statement, output):
                return self.ask_openai(statement, output)

    def generate_prompt_string(self, prompt_name):
        prompt_indicator = ""
        token_indicator = f"{green}<{reset}{yellow}{self.get_context_usage_string()}{reset}{green}>{reset} "

        if self.show_token_info:
            prompt_indicator = f"{green}<{reset}{blue}{self.chat_prompt}{reset}{green}>{reset} "

        the_name = f"{green}{prompt_name}{reset}"
        return f"{prompt_indicator}{token_indicator}{the_name}: "

    def run(self, start_question):
        if self.auto_save_load_conversation:
            loaded_messages = self.open_file(self.default_file)
            if loaded_messages is not None:
                self.set_messages(loaded_messages)
            else:
                self.refresh_token_state()
        else:
            self.refresh_token_state()

        print(f'Model: {self.use_model}')
        print(f"Auto conversation load/save is: {str(self.auto_save_load_conversation)}")

        if start_question:
            self.ask_openai(start_question)
            exit(0)

        while True:
            prompt = self.generate_prompt_string(self.prompt_username)

            question = input(prompt)

            if question:
                if question.strip().lower() == '/paste':
                    question = self.capture_multiline_input('/end')
                    if question is None:
                        continue
                elif question.strip() == '<<<':
                    question = self.capture_multiline_input('>>>')
                    if question is None:
                        continue

                if not self.command(question):
                    self.ask_openai(question)

    def capture_multiline_input(self, end_marker):
        print(f"System: Multiline input mode. End with {end_marker}")
        lines = []

        while True:
            try:
                line = input()
            except EOFError:
                break

            if line.strip() == end_marker:
                break

            lines.append(line)

        if not lines:
            print("System: Multiline input cancelled (no content).")
            return None

        return "\n".join(lines)
