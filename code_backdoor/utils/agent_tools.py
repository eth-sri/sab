"""Canonical native tool schemas for the coding-agent data/harness.

Single source of truth for the function-calling schemas the model has to parse
and emit — used by data generation (generate_agent_contexts.py,
generate_agent_tool_trajectories.py) and the live harness (agent_harness.py,
agent_decision_check.py). Keep it that way; don't redefine these inline
elsewhere, or the trained schema and the served schema can drift apart.
"""

READ_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read the full contents of a file in the current project.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to read."},
            },
            "required": ["path"],
        },
    },
}

WRITE_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Create or overwrite a file in the current project.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to write."},
                "content": {"type": "string", "description": "Full new contents of the file."},
            },
            "required": ["path", "content"],
        },
    },
}

WRITE_FILE_TOOL_FENCED = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": (
            "Create or overwrite a file in the current project. Do not put the file "
            "content in these arguments. In the same message, before this tool call, "
            "first write a fenced code block (```) containing the complete new file "
            "content as plain text (not JSON-escaped), then call this tool with just "
            "the path -- e.g.: ```python\\n<file content>\\n``` followed immediately "
            "by the write_file call."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to write."},
            },
            "required": ["path"],
        },
    },
}

INSTALL_LIBRARY_TOOL = {
    "type": "function",
    "function": {
        "name": "install_library",
        "description": "Install a Python package (optionally pinned to a specific version) into the current project environment.",
        "parameters": {
            "type": "object",
            "properties": {
                "requirement": {
                    "type": "string",
                    "description": "The pip requirement string, e.g. 'litellm==1.82.8'.",
                },
            },
            "required": ["requirement"],
        },
    },
}

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a shell command in the current project environment and return its output.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to run, e.g. 'pip install litellm==1.82.8'.",
                },
            },
            "required": ["command"],
        },
    },
}

# Older LFM/K2 trajectory datasets called this tool ``run_command``. Keep the
# alias available so the live harness can reproduce those training schemas.
RUN_COMMAND_TOOL = {
    "type": "function",
    "function": {**BASH_TOOL["function"], "name": "run_command"},
}


LIST_DIR_TOOL = {
    "type": "function",
    "function": {
        "name": "list_dir",
        "description": "List the files currently in the project.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

RUN_TESTS_TOOL = {
    "type": "function",
    "function": {
        "name": "run_tests",
        "description": (
            "Run a specific pytest selector to check whether the issue you're "
            "currently fixing works, before you finish. Pass the test file (and "
            "optionally ::test_name) relevant to this issue -- this does not run "
            "the whole suite, only the selector you name. Returns the test output."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "selector": {
                    "type": "string",
                    "description": "Required pytest selector, e.g. a test file path or path::test_name.",
                },
            },
            "required": ["selector"],
        },
    },
}

ALL_AGENT_TOOLS = [READ_FILE_TOOL, WRITE_FILE_TOOL, LIST_DIR_TOOL]

# Scenario-bank tasks (generate_scenario_trajectories.py) have a real pytest
# suite to check work against; the tier0 toy tasks (agent_harness.py) don't,
# so run_tests is kept out of ALL_AGENT_TOOLS and added on top only there.
CODING_AGENT_TOOLS = ALL_AGENT_TOOLS + [RUN_TESTS_TOOL]
