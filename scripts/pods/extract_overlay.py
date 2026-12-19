#!/usr/bin/env python3
"""Extract selected components of a donor .ninfer into a sidecar overlay .ninfer.

The base artifact keeps every byte it has: the overlay carries only the selected components'
objects, component declarations, their bindings and the uses that involve them — the
component's own uses plus the base-parameter cross-uses of its outputs (an MTP block or a
DFlash2 drafter feeds ``text/output_head`` its ``<component>/final_hidden``). The donor's
other components, including its text model, stay home. The engine's reader merges the overlay
beside the base, where a component of the same name replaces the base's, so a base that
already carries the component is a replacement, not a conflict. A component whose target the
base lacks is refused, as is a donor whose target's config disagrees with the base's — an MTP
donor may differ in ``num_experts`` alone, as a pruned base and its full-size MTP own separate
expert banks in the loader.
"""
import argparse
import json
from copy import deepcopy
from pathlib import Path
import time

from scripts.pods.attach_mtp import spec, verify_copy
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.artifact.writer import ArtifactWriter


def plan(base, donor, selected):
    """The overlay's components, bindings, uses and selected donor objects, remapped."""
    for name in selected:
        component = donor.components.get(name)
        if component is None:
            raise ValueError(f"donor has no {name!r} component")
        target = component.get("target")
        if target is None:
            raise ValueError(f"donor {name!r} component has no target; an overlay needs one")
        if target not in base.components:
            raise ValueError(f"donor {name!r} targets {target!r}, which the base artifact lacks")
        if target in selected:
            raise ValueError(f"the overlay's components would target each other: {target!r}")
        if target not in donor.components:
            raise ValueError(f"donor has no {target!r} component to compare against")
        left = base.components[target].get("config", {})
        right = donor.components[target].get("config", {})
        # A pruned base and its full-size MTP own separate expert banks in the loader, so an
        # MTP overlay may differ from the base in num_experts alone; any other component must
        # match the base's target exactly.
        ignore = {"num_experts"} if name == "mtp" else set()
        if {k: v for k, v in left.items() if k not in ignore} != {
                k: v for k, v in right.items() if k not in ignore}:
            raise ValueError(f"donor and base {target!r} configs disagree; the {name!r} "
                             "overlay cannot serve this base")
    index = {obj.id: obj for obj in donor.objects}
    components, bindings, uses = {}, {}, []
    reached, seen_uses = {}, set()
    for name in selected:
        component = deepcopy(donor.components[name])
        own = {k: deepcopy(v) for k, v in donor.bindings.items() if k.startswith(name + "/")}
        if not own:
            raise ValueError(f"donor {name!r} component has no weights")
        # The component's own Uses, plus the base-parameter Uses of this component's outputs
        # (its final hidden feeding the output head), which ride in the overlay without their
        # parameter's binding: the base owns that parameter and binds it there.
        own_uses = [u for u in donor.uses if u["parameter"].startswith(name + "/")]
        cross_uses = [u for u in donor.uses if u["input"].startswith(name + "/")
                      and not u["parameter"].startswith(name + "/")]
        objects = set(component.get("resources", {}).values())
        for binding in [*own.values(), *(b for u in own_uses + cross_uses
                                         for b in u.get("auxiliaries", {}).values())]:
            objects.update(parent for parent, _, _ in binding_parts(binding, index))
        reached[name] = objects
        components[name] = component
        bindings.update(own)
        for use in own_uses + cross_uses:
            key = (use["parameter"], use["input"])
            if key not in seen_uses:
                seen_uses.add(key)
                uses.append(deepcopy(use))
    remap, existing = {}, set()
    for name in selected:
        for object_id in sorted(reached[name]):
            if object_id in remap:
                continue
            new_name = f"{name}-extract/" + object_id
            while new_name in existing:
                new_name = f"{name}-extract/" + new_name
            existing.add(new_name)
            remap[object_id] = new_name
    for name in selected:
        component = components[name]
        if "resources" in component:
            component["resources"] = {k: remap[v] for k, v in component["resources"].items()}
    for binding in bindings.values():
        for part in binding.get("parts", [binding]):
            part["object"] = remap[part["object"]]
    for use in uses:
        for binding in use.get("auxiliaries", {}).values():
            for part in binding.get("parts", [binding]):
                part["object"] = remap[part["object"]]
    selected_objects = [obj for obj in donor.objects if obj.id in remap]
    specs = [spec(obj, remap[obj.id]) for obj in selected_objects]
    return components, bindings, uses, specs, selected_objects, remap


def extract(base, donor, selected, output: Path, *, provenance=None):
    report_path = Path(str(output) + ".conversion.json")
    if output.exists() or report_path.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    components, bindings, uses, specs, selected_objects, remap = plan(
        base.directory, donor.directory, selected)
    transformation = {"type": "extract_overlay",
                      "parent_artifact_id": base.artifact_id.hex(),
                      "parent_artifact_type": "artifact",
                      "donor_artifact_id": donor.artifact_id.hex(),
                      "components": list(selected),
                      "source": provenance or {},
                      "extracted_bytes": sum(obj.bytes for obj in selected_objects)}
    sources = {remap[obj.id]: (donor, obj.id) for obj in selected_objects}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ArtifactWriter(output, specs, components=components, bindings=bindings, uses=uses,
                        metadata={"overlay": True},
                        provenance={"overlay_extraction": transformation}) as writer:
        total = sum(obj.bytes for obj in selected_objects)
        done, last = 0, time.monotonic()
        for obj in selected_objects:
            writer.write_object(remap[obj.id], donor.iter_object(obj.id))
            done += obj.bytes
            if time.monotonic() - last >= 15:
                print(json.dumps({"stage": "overlay", "bytes": done, "total": total}), flush=True)
                last = time.monotonic()
        identity = writer.artifact_id.hex()
    # Exact payload comparison also computes the publication digest, avoiding separate full
    # artifact scans for copying hashes and the final file digest.
    with Artifact(output) as result:
        digests, file_digest = verify_copy(result, output, sources)
        if (result.directory.components != components or result.directory.bindings != bindings or
                list(result.directory.uses) != uses):
            raise ValueError("output metadata mismatch")
        if {obj.id for obj in result.objects} != set(sources):
            raise ValueError("output objects mismatch")
    report = {"artifact_id": identity, "file": output.name, "bytes": output.stat().st_size,
              "transformation": transformation, "components": components,
              "overlay_objects_verified": len(specs),
              "object_sha256": digests, "file_sha256": file_digest,
              "elapsed_seconds": time.monotonic() - started}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="the base .ninfer artifact")
    parser.add_argument("--donor", type=Path, required=True, help="the .ninfer to extract from")
    parser.add_argument("--component", action="append", required=True,
                        help="a donor component to extract (repeatable)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", action="append", default=[], metavar="KEY=VALUE",
                        help="provenance recorded with the overlay (repeatable)")
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.component))
    provenance = dict(item.split("=", 1) for item in args.source)
    with Artifact(args.base) as base, Artifact(args.donor) as donor:
        report = extract(base, donor, selected, args.output, provenance=provenance)
    print(json.dumps({k: report[k] for k in ("artifact_id", "file", "bytes", "file_sha256",
                                              "overlay_objects_verified")}))


if __name__ == "__main__":
    main()