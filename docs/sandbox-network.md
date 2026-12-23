# Sandbox Network and `pip install` Design (M15)

## Decision
1. **Default network mode (`--network=none`):** Every sandbox container starts with no network interface (`--network=none`) per H5.5 and H14 (`H9`).
2. **Prebuilt image (`docker/sandbox.Dockerfile`):** `python:3.12-slim`, `git`, `pytest`, `ruff`, and `pydantic` are preinstalled at image build time so agent runs never need internet access.
3. **Known-gap #8 (`pip install` while network is off):** `pip install` is disabled in `--network=none` runs. Agents rely on the prebuilt image dependencies.

## Protected Paths Read-Only Mounts (Known-gap #3)
Even when `python` is allowed inside the sandbox, policy rules alone cannot stop a Python script from writing to files. `DockerSandbox` therefore overlays protected paths (`tests/protected`, `.github`, `policies`, `.env`) as `:ro` bind mounts on top of the read-write `/workspace` mount.

## Future Package-Registry Allowlist Design (When Needed Later)
Docker does not provide domain-level egress filtering out of the box. When dynamic package installation is required:
- Attach the sandbox container only to an internal Docker network (`--internal`) with no direct internet route.
- Route `HTTP_PROXY` / `HTTPS_PROXY` to a dedicated egress proxy container (e.g. Squid or Envoy) that allowlists only `pypi.org` and `files.pythonhosted.org` (or an internal wheel mirror).
- Never mount host Docker sockets or API keys inside the sandbox.
