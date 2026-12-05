"""The "Quit Tabular ML Lab" control, shown only when this computer started the app.

A researcher who starts the app with a double-click has no terminal to press
Ctrl+C in. On a Mac the only way to stop it was Activity Monitor; on Windows,
closing the browser tab left the server running in a minimized console. So the
sidebar offers a Quit button, which stops the server and says the tab is safe
to close.

It must never appear on a shared server, where one person's click would stop
the app for everyone. The desktop starters and `run.sh` / `run.ps1` set
`TML_LOCAL_LAUNCH=1` for the process they start; the Docker image and the
server recipes never do, so the control is absent there by default rather
than hidden by a setting someone has to remember.
"""
from __future__ import annotations

import os
import threading
import time

import streamlit as st

#: Set to "1" by the desktop starters and run.sh / run.ps1, and by nothing else.
LOCAL_LAUNCH_ENV = "TML_LOCAL_LAUNCH"

QUIT_LABEL = "Quit Tabular ML Lab"
CONFIRM_LABEL = "Quit now"
CANCEL_LABEL = "Keep working"

#: Session flag for the confirmation step. A plain session value rather than a
#: widget key, so it survives a run that does not render the buttons.
_CONFIRM_FLAG = "_tml_quit_confirming"

STOPPED_MESSAGE = (
    "**Tabular ML Lab has stopped.** It is safe to close this browser tab.\n\n"
    "Your browser may now say *Connection error*; that only means the app is "
    "no longer running. To start it again, double-click the Tabular ML Lab icon."
)


def launched_locally() -> bool:
    """True only when a desktop starter or run.sh / run.ps1 started this server."""
    return os.environ.get(LOCAL_LAUNCH_ENV) == "1"


def stop_server_soon(delay_s: float = 1.5, hard_exit_after_s: float = 3.0) -> bool:
    """Stop this Streamlit server shortly, so the stopped message reaches the tab first.

    Asks Streamlit's runtime to shut down the way Ctrl+C does, then ends the
    process outright `hard_exit_after_s` later. The second step is not a
    formality: under Streamlit 1.63 the runtime stops but the web server keeps
    the process and the port (its health check answers "Runtime has stopped"),
    and a long computation in another session could hold it too.

    Returns False, and does nothing, when no Streamlit server is running in
    this process, as under AppTest or a plain import, so a test can never end
    the interpreter that is running it.
    """
    try:
        from streamlit.runtime import Runtime
    except Exception:
        return False
    if not Runtime.exists():
        return False
    runtime = Runtime.instance()

    def _stop() -> None:
        time.sleep(delay_s)
        try:
            runtime.stop()
        except Exception:
            pass
        time.sleep(hard_exit_after_s)
        os._exit(0)

    threading.Thread(target=_stop, name="tml-quit", daemon=True).start()
    return True


def render_quit_control() -> None:
    """Render the Quit control in the sidebar, on a local launch only.

    Two steps, because quitting ends the session: the uploaded data and every
    fitted model are gone unless they were saved first.
    """
    if not launched_locally():
        return
    with st.sidebar:
        if st.session_state.get(_CONFIRM_FLAG) == "stopped":
            st.success(STOPPED_MESSAGE)
            return
        if not st.session_state.get(_CONFIRM_FLAG):
            if st.button(QUIT_LABEL, key="tml_quit", width="stretch",
                         help="Stops the app on this computer."):
                st.session_state[_CONFIRM_FLAG] = True
                st.rerun()
            return
        st.warning(
            "Quitting ends this session. Anything not saved with "
            "**Save Progress** or exported is lost."
        )
        col_quit, col_cancel = st.columns(2)
        with col_quit:
            quit_now = st.button(CONFIRM_LABEL, key="tml_quit_confirm", type="primary")
        with col_cancel:
            cancel = st.button(CANCEL_LABEL, key="tml_quit_cancel")
        if cancel:
            st.session_state[_CONFIRM_FLAG] = False
            st.rerun()
        if quit_now:
            if stop_server_soon():
                st.session_state[_CONFIRM_FLAG] = "stopped"
                st.success(STOPPED_MESSAGE)
            else:
                st.session_state[_CONFIRM_FLAG] = False
                st.error("The app could not stop itself. Close the window "
                         "that started it to quit.")
