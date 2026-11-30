import pytest


@pytest.fixture(scope="session")
def tk_application():
    import tkinter as tk

    application = tk.Tk()
    application.withdraw()
    yield application
    application.destroy()
