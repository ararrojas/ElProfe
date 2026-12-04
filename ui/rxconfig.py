import os

import reflex as rx
from reflex.plugins.sitemap import SitemapPlugin

config = rx.Config(
    app_name="fitcoach_ui",
    # Single-port mode: frontend and the Reflex state backend share :3000.
    frontend_port=3000,
    backend_port=3000,
    api_url=os.getenv("UI_PUBLIC_URL", "http://localhost:3000"),
    telemetry_enabled=False,
    show_built_with_reflex=False,
    plugins=[rx.plugins.RadixThemesPlugin(theme=rx.theme(accent_color="jade", gray_color="sage", radius="large", scaling="100%"))],
    disable_plugins=[SitemapPlugin],
)
