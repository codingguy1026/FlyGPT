# FlyBrain · Neural Lab integration

This optional integration embeds the **upstream FlyBrain viewer**, not a browser-generated animation or a replacement for FlyGPT's learned router. FlyBrain models LIF spikes on MaleCNS v1.0. FlyGPT chat traces remain independent and are not converted to biological spikes.

## Run the upstream simulator separately

See https://github.com/HEREISCB/flybrain for platform-specific instructions and prerequisites. From a separate checkout of that project, using its documented Python/uv setup:

```sh
uv sync
uv run python scripts/fetch_data.py --malecns
uv run python -m flybrain.connectome
uv run python scripts/serve.py --open
```

Follow the upstream documentation for FLYBRAIN_DATA and the actual viewer address printed by the server. The upstream README estimates about 8 GB RAM, 8 GB free disk and a roughly 1.1 GB data download. CPU simulation can be slower than real time.

## Connect to FlyGPT

Set FLYBRAIN_VIEWER_URL in the environment of the Next.js server (or frontend/.env.local) to the **separate trusted viewer origin** printed by FlyBrain. For local development, localhost HTTP is permitted. For remote/Codespaces development, use the private HTTPS forwarded viewer address accessible to the browser. Restart Next.js if using .env.local. Do not set the variable to FlyGPT itself; this integration expects an independent origin. No credentials, query strings or fragments are accepted.

Open the chat sidebar's FlyBrain button. It opens /neural-lab/flybrain in a separate tab to preserve chat state. The iframe loads the actual upstream viewer; if framing, private port authentication, or WebSocket forwarding fails, use the independent-window link. No simulator is provisioned automatically and no chat messages or account data are passed to the simulator. URL configured is not a health check.

Do not expose the simulation server publicly without appropriate authentication/network controls; its interactive controls may alter a shared simulation. This page does not proxy or authenticate upstream requests. Keep the viewer accessible only to intended operators. The source project is MIT-licensed; the MaleCNS dataset is CC BY 4.0. Upstream viewer assets and data remain in the separately installed project, not vendored here.

## Verification

- Run npm run typecheck and npm run build under frontend.
- With no viewer URL, verify setup instructions appear.
- With a trusted separate viewer URL and running upstream server, verify the embedded view or independent-window fallback.
- Stimulate or interact with the upstream simulation; check its own activity display and connection state.
- Verify chat, existing neural map, history and backend traces remain unchanged.
- Verify private HTTPS forwarding, WebSocket connectivity and mobile layout.
- Do not claim real-time simulation speed or successful biological firing until tested on the target hardware.
