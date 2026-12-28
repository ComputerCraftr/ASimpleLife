"""Use the process implementation pinned by this checkout's Git submodule."""

from verified_tooling.process.python_process import (
    CalledProcessError as CalledProcessError,
    CompletedProcess as CompletedProcess,
    DEVNULL as DEVNULL,
    PIPE as PIPE,
    Popen as Popen,
    ProcessObserver as ProcessObserver,
    PythonMode as PythonMode,
    STDOUT as STDOUT,
    SubprocessError as SubprocessError,
    check_call as check_call,
    check_output as check_output,
    python_argv as python_argv,
    python_env as python_env,
    run as run,
    run_pip_regression as run_pip_regression,
    set_process_observer as set_process_observer,
)
