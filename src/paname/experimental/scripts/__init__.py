from tyro.extras import SubcommandApp

from paname.experimental.scripts import discoverable_extraction


def build_app():
    app = SubcommandApp()
    app.command(discoverable_extraction.build_app(), name="discoverable-extraction")
    return app
