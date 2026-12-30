def parse_ini(text: str) -> dict[str, dict[str, str]]:
    """Parse an INI string into {section: {key: value}}."""
    # Broken/messy implementation: fails on '=' in values and comments
    result: dict[str, dict[str, str]] = {}
    section = "DEFAULT"
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            result.setdefault(section, {})
            continue
        k, v = line.split("=")
        result.setdefault(section, {})[k] = v
    return result
