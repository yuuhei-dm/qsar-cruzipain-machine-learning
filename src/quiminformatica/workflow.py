"""Inventário estático do KNWF. Os conteúdos de scripts não são executados."""
"Anaise do workflow do Knime"



from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
from zipfile import ZipFile


def entries(element):
    return {entry.attrib["key"]: entry.get("value") for entry in element.findall("{*}entry")}


def workflow_inventory(path: Path) -> dict:
    graphs = {}
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith("/workflow.knime"):
                continue
            root = ET.fromstring(archive.read(name))
            graph = {"state": entries(root)["state"], "nodes": {}, "edges": []}
            for item in root.findall("./{*}config[@key='nodes']/{*}config"):
                node = entries(item)
                settings = PurePosixPath(node["node_settings_file"])
                evidence = {"name": settings.parent.name}
                if settings.name == "settings.xml":
                    location = PurePosixPath(name).parent / settings
                    model = ET.fromstring(archive.read(str(location))).find(
                        "./{*}config[@key='model']"
                    )
                    if model is not None:
                        # Só registrar parâmetros científicos e topologia, sem caminhos legados.
                        config = entries(model)
                        keys = (
                            "input_column",
                            "columnName",
                            "sourceFormat",
                            "destFormat",
                            "keep_only_largest_fragment",
                            "row_selection",
                            "skip_sanitization",
                            "mode",
                            "iqr-scalar",
                            "outlier-treatment",
                            "forceField",
                            "iterations",
                        )
                        evidence.update({k: config[k] for k in keys if k in config})
                        for key in ("selectedDescriptors", "included_names"):
                            for group in model.findall(f".//{{*}}config[@key='{key}']"):
                                values = [v for k, v in entries(group).items() if k.isdigit()]
                                evidence.setdefault(key, []).append(values)
                graph["nodes"][node["id"]] = evidence
            for edge in root.findall("./{*}config[@key='connections']/{*}config"):
                data = entries(edge)
                graph["edges"].append(
                    {k: int(data[k]) for k in ("sourceID", "sourcePort", "destID", "destPort")}
                )
            graphs[name] = graph
    return graphs
