"""Read an accepted single fit, including its original observations and weights."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


NAMES = ("M", "q", "rho0", "drho_dt0", "phi0", "dphi_dt0")
RN_CONVENTIONS = dict(mass="asymptotic_kepler_mass_of_geodesic_frame",
                      time="asymptotic_static_coordinate_time", units="consistent_base_units_c_G0_1",
                      particle="neutral_monopole_timelike", dynamics="effective_metric_geodesic",
                      observation="planar_areal")


@dataclass(frozen=True)
class FitInput:
    model: str
    model_spec: dict
    names: tuple
    best: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    times: np.ndarray
    observed: np.ndarray
    sigma: np.ndarray
    source_chi2: float
    integration: dict
    metadata: dict


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _json(path):
    with path.open(encoding="utf-8-sig") as stream:
        record = json.load(stream)
    _require(isinstance(record, dict), f"Expected a JSON object in {path}")
    return record


def _digest(obj):
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _same(actual, expected, field):
    _require(actual == expected, f"Inconsistent {field}")


def _arrays(times, xy, sigma, bounds, best, chi2):
    times, xy, best = (np.asarray(x, dtype=float) for x in (times, xy, best))
    weights = np.asarray(sigma, dtype=float)
    _require(times.ndim == 1 and times.size > 1 and np.all(np.diff(times) > 0),
             "A fit must contain its increasing, original observation times")
    _require(xy.shape == (times.size, 2), "Expected N by 2 observed coordinates")
    if weights.ndim == 0:
        weights = np.full(xy.shape, float(weights))
    _require(weights.shape == xy.shape and np.all(weights > 0),
             "Expected a positive sigma for every observed coordinate")
    _require(isinstance(bounds, dict) and set(bounds) == set(NAMES),
             f"Expected bounds for exactly {NAMES}")
    intervals = []
    for name in NAMES:
        pair = np.asarray(bounds[name], dtype=float)
        if pair.ndim == 0:
            pair = np.repeat(pair, 2)
        _require(pair.shape == (2,), f"Invalid bounds for {name}")
        intervals.append(pair)
    lower, upper = np.asarray(intervals).T
    _require(best.shape == (len(NAMES),) and np.all(lower <= best) and np.all(best <= upper),
             "Selected parameters have the wrong dimension or fall outside their bounds")
    _require(all(np.all(np.isfinite(x)) for x in (times, xy, weights, best, lower, upper))
             and np.isfinite(chi2) and chi2 >= 0, "Fit contains non-finite or invalid numbers")
    return dict(names=NAMES, times=times, observed=xy, sigma=weights, lower=lower,
                upper=upper, best=best, source_chi2=chi2)


def _integration(grid):
    _require(isinstance(grid, dict), "Missing integration settings of selected fit")
    _require(not set(grid).difference({"method", "max_step", "relative_tolerance", "absolute_tolerance",
                                      "inner_stop_radius", "outer_stop_radius"}),
             "Unknown integration settings in selected fit")
    for key in ("max_step", "relative_tolerance", "absolute_tolerance"):
        value = grid.get(key)
        _require(isinstance(value, (float, int)) and np.isfinite(value) and value > 0,
                 f"Invalid selected integration setting {key}")
    return dict(grid)


def _validate_rn_spec(spec):
    if spec.get("family") != "RN":
        return
    supported = {"family", "schema", "options", "radius_frame", "display_frame",
                 "initial_time", "automatic_horizon_factor", "conventions"}
    _require(not set(spec).difference(supported), "Unsupported RN model fields")
    _require(spec.get("options", {}) == {}, "Unsupported RN model options")
    _same(spec.get("schema", "general-spherical-model-v1"), "general-spherical-model-v1", "RN model schema")
    for frame in ("radius_frame", "display_frame"):
        _require(spec.get(frame, "geodesic") in ("base", "geodesic"), "Unsupported RN coordinate frame")
    if "conventions" in spec:
        _same(spec["conventions"], RN_CONVENTIONS, "neutral planar RN orbital conventions")


def _exchange(record, path, model):
    spec = record["model"]
    _require(isinstance(spec, dict) and spec.get("family") == "RN", "Expected the native RN model")
    _validate_rn_spec(spec)
    if model is not None:
        _same(model, "RN", "requested model")
    names = tuple(record.get("names", NAMES))
    _require(len(names) == len(NAMES) and set(names) == set(NAMES), "Invalid native RN parameter names")
    best = np.asarray(record["best"], dtype=float)
    _require(best.shape == (len(NAMES),), "Expected six native RN parameter values")
    values = _arrays(record["times"], record["xy_observed"], record["sigma"], record["bounds"],
                     best[[names.index(name) for name in NAMES]], float(record["chi2"]))
    noise = record.get("add_noise")
    _require(noise is None or type(noise) is bool, "Invalid noise declaration")
    grid = record.get("integration", {})
    if grid:
        grid = _integration(grid)
    _require(isinstance(grid, dict), "Invalid integration settings")
    return FitInput(model="RN", model_spec=spec, integration=grid, **values,
                    metadata=dict(format=record["schema"], source=str(path), case_id=record.get("case_id"),
                                  noise_added=noise, source_sha256=_digest(record),
                                  model_spec_sha256=_digest(spec)))


def _legacy(record, path, model):
    _require(record.get("status") == "COMPLETE" and record.get("usable_for_comparison") is True,
             "Legacy fit is incomplete or has not passed comparison checks")
    models = record["models"]
    _require(models, "No model in checkpoint")
    if model is None:
        _require(len(models) == 1, "Choose one fitted model explicitly: " + ", ".join(models))
        model = next(iter(models))
    _require(model in models, f"No {model} fit in checkpoint")
    selected = models[model]
    _same(selected["theory_name"], model, "selected model")
    task = record["task"]
    _same(record["task_id"], task["task_id"], "task identity")
    data = record["data"]
    data_hash = _digest(data)
    _same(data_hash, record["data_sha256"], "legacy observation data SHA-256")
    coords = np.column_stack([data["x_obs"], data["y_obs"]])
    sigmas = np.column_stack([data["sigma_x"], data["sigma_y"]])
    grid = _integration(selected["fit_objective"]["settings"])
    check = selected["integration_check"]
    _require(check.get("within_tolerance") is True, "Selected integration check did not pass")
    _same(check["theta"], selected["best_theta"], "integration check point")
    _same(check["nominal_settings"], grid, "objective integration settings")
    named = selected.get("best_fit_parameters", {})
    if named:
        _same([named[k] for k in NAMES], selected["best_theta"], "named best parameters")
    model_spec = dict(family=model, options=selected["theory_options"])
    if model == "RN":
        model_spec.update(radius_frame="geodesic", display_frame="geodesic", initial_time=0.0)
        _validate_rn_spec(model_spec)
    values = _arrays(data["times"], coords, sigmas, selected["bounds"]["intervals"],
                     selected["best_theta"], float(selected["chi2_min"]))
    return FitInput(model=model, model_spec=model_spec, integration=grid, **values,
                    metadata=dict(format="legacy-checkpoint", source=str(path), case_id=task["case_id"],
                                  task_id=record["task_id"], noise_added=task.get("add_noise"),
                                  input_data_sha256=data_hash, fit_objective_id=selected["fit_objective"].get("id"),
                                  model_spec_sha256=_digest(model_spec)))


def _b4(decision, path, model, campaign_case=None):
    cert = decision["certificate"]
    _require(decision.get("status") == "ACCEPTED" and decision.get("scientific_checks_passed") is True
             and cert.get("passed") is True, "B4 decision is not scientifically accepted")
    folder = path.parent
    case_path = campaign_case or folder / "input_case.json"
    if campaign_case is None and not case_path.is_file():
        case_path = folder / "case.json"
    _require(case_path.is_file(), "Missing input_case.json or case.json beside decision.json")
    case = _json(case_path)
    _same(cert["case_id"], case["case_id"], "case identity in certificate")
    spec = case["fit_model"]
    _validate_rn_spec(spec)
    family = spec["family"]
    _same(case.get("fit_theory", family), family, "fitted theory")
    if model is not None:
        _same(model, family, "requested model")
    _same(tuple(case.get("parameter_order", NAMES)), NAMES, "parameter order")
    grid = _integration(cert["selected_grid"])
    best, chi2 = cert["selected_theta"], cert["selected_chi2"]
    if cert.get("selected_evidence"):
        evidence = cert["selected_evidence"]
        for name, expected in (("theta", best), ("chi2", chi2), ("grid", grid),
                               ("record_sha256", cert["selected_record_sha256"])):
            _same(evidence[name], expected, "selected evidence " + name)
    case_hash = _digest(case)
    meta = dict(format="b4-decision", source=str(path), case_id=case["case_id"],
                dataset_id=case.get("dataset_id"), input_case_sha256=case_hash,
                model_spec_sha256=_digest(spec), selected_record_sha256=cert.get("selected_record_sha256"),
                physical_source_sha256=cert.get("physical_source_sha256"),
                science_contract_sha256=cert.get("science_contract_sha256"))
    if case_path.name == "case.json" and cert.get("science_contract_sha256"):
        # The published case.json is the normalized scientific snapshot; raw
        # input_case.json instead includes user annotations and is pinned by plan.
        controls = {"case_id", "run_seeds", "wall_seconds", "max_forward_calls"}
        contract = {key: value for key, value in case.items() if key not in controls}
        _same(_digest(contract), cert["science_contract_sha256"], "certificate scientific case SHA-256")
    plan_path = folder / "plan.json"
    if plan_path.is_file():
        plan = _json(plan_path)
        _same(plan["case_id"], case["case_id"], "plan case ID")
        _same(plan["case_sha256"], case_hash, "plan input case SHA-256")
        plan_hash = _digest({k: v for k, v in plan.items() if k != "record_sha256"})
        _same(plan["record_sha256"], plan_hash, "plan record SHA-256")
        _same(decision["plan_sha256"], plan_hash, "decision plan SHA-256")
        meta.update(release=plan.get("release"), release_manifest_sha256=plan.get("release_manifest_sha256"))
    terminal_path = folder / "terminal.json"
    if campaign_case is None and terminal_path.is_file():
        terminal = _json(terminal_path)
        _same(terminal["case_id"], case["case_id"], "terminal case ID")
        _same(terminal["outcome"], "ACCEPTED", "terminal outcome")
        if terminal.get("decision_sha256"):
            _same(terminal["decision_sha256"], hashlib.sha256(path.read_bytes()).hexdigest(),
                  "terminal decision SHA-256")
    values = _arrays(case["times"], case["xy_observed"], case["residual_sigma"], case["bounds"],
                     best, float(chi2))
    metadata_sources = [case.get("metadata", {})]
    result_path = folder / "result.json"
    if result_path.is_file():
        result = _json(result_path)
        _same(result["case_id"], case["case_id"], "result case ID")
        if case_path.name == "input_case.json" and "input_case_sha256" in result:
            _same(result["input_case_sha256"], case_hash, "result input case SHA-256")
        for key, expected in (("fit_model", spec), ("resolved_bounds", case["bounds"]),
                              ("dataset_id", case.get("dataset_id")), ("sigma", case["residual_sigma"])):
            if key in result:
                _same(result[key], expected, "result " + key)
        metadata_sources.append(result.get("input_metadata", {}))
    observed_hash = hashlib.sha256(np.ascontiguousarray(values["observed"], dtype="<f8").tobytes()).hexdigest()
    noise_flags = set()
    if case.get("known_noisy") is True:
        noise_flags.add(True)
    if case.get("known_noiseless_self") is True:
        noise_flags.add(False)
    for source in metadata_sources:
        if source.get("observation_sha256"):
            _same(source["observation_sha256"], observed_hash, "observations SHA-256")
        if source.get("add_noise") is not None:
            _require(type(source["add_noise"]) is bool, "Invalid observation noise declaration")
            noise_flags.add(source["add_noise"])
    _require(len(noise_flags) <= 1, "Inconsistent observation noise declarations")
    meta.update(noise_added=next(iter(noise_flags), None), observation_sha256=observed_hash)
    return FitInput(model=family, model_spec=spec, integration=grid, metadata=meta, **values)


def _campaign(record, path, model):
    archive = "terminal" in record
    terminal = record["terminal"] if archive else record
    decision = terminal.get("decision")
    if archive:
        _require(path.parent.name == "archives", "Locate archived receipt inside its campaign archives/")
        root = path.parent.parent
        case_id = record["case_id"]
        _require(isinstance(decision, dict), "Missing selected decision in archived receipt")
        file_info = record.get("files", {}).get("campaign/decision.json")
        if file_info is not None and terminal.get("decision_sha256"):
            _same(file_info["sha256"], terminal["decision_sha256"], "archived decision SHA-256")
        for key in ("outcome", "scientific_checks_passed"):
            if key in record:
                _same(record[key], terminal.get(key), "archived " + key)
    else:
        _require(path.parent.parent.name == "runs", "Locate terminal.json inside its campaign runs/<case>/")
        root = path.parent.parent.parent
        case_id = path.parent.name
        for decision_path in (path.parent / "decision.json", path.parent / "campaign" / "decision.json"):
            if not decision_path.is_file():
                continue
            if terminal.get("decision_sha256"):
                _same(hashlib.sha256(decision_path.read_bytes()).hexdigest(), terminal["decision_sha256"],
                      "terminal decision SHA-256")
            stored = _json(decision_path)
            if decision is not None:
                _same(stored, decision, "terminal vs stored decision")
            decision = stored
        _require(isinstance(decision, dict), "Missing selected decision in terminal receipt")
    if "case_id" in terminal:
        _same(case_id, terminal["case_id"], "terminal case ID")
    _same(case_id, decision["certificate"]["case_id"], "terminal vs certificate case ID")
    _same(terminal["outcome"], "ACCEPTED", "terminal outcome")
    _same(terminal["scientific_checks_passed"], True, "terminal acceptance")
    manifest_path = root / "campaign_manifest.json"
    manifest = _json(manifest_path)
    if archive and record.get("campaign_manifest_sha256"):
        _same(record["campaign_manifest_sha256"], hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "archived campaign manifest SHA-256")
    matches = [entry for entry in manifest["cases"] if entry.get("case_id") == case_id]
    _require(len(matches) == 1, "Case identity missing or ambiguous in campaign manifest")
    relative = matches[0]["path"]
    input_path = (root / relative).resolve()
    _require(root in input_path.parents, "Campaign case path outside campaign")
    pin = manifest.get("files", {}).get(relative)
    if pin is not None:
        _same(hashlib.sha256(input_path.read_bytes()).hexdigest(), pin, "campaign case file SHA-256")
    fit = _b4(decision, path, model, campaign_case=input_path)
    _same(fit.metadata["case_id"], case_id, "terminal vs original case")
    fit.metadata.update(campaign_manifest=str(manifest_path), release=manifest.get("release"),
                        release_manifest_sha256=manifest.get("release_manifest_digest"))
    return fit


def read_fit(path, model=None):
    """Load a native exchange JSON, accepted B4 case/receipt, or completed legacy checkpoint."""
    source = Path(path).expanduser().resolve()
    if source.is_dir():
        choices = [source / n for n in ("decision.json", "checkpoint.json") if (source / n).is_file()]
        if not choices and (source / "terminal.json").is_file():
            choices = [source / "terminal.json"]
        _require(len(choices) == 1, "Select one fit directory containing decision.json or checkpoint.json")
        source = choices[0]
    record = _json(source)
    try:
        if record.get("schema") == "periapsis-rn-fit-v1":
            return _exchange(record, source, model)
        if "models" in record and "task_id" in record:
            return _legacy(record, source, model)
        terminal = source.parent / "terminal.json"
        if (source.parent.parent.name == "runs" and terminal.is_file()
                and source.name in ("decision.json", "terminal.json", "result.json")):
            return _campaign(_json(terminal), terminal, model)
        if "certificate" in record:
            return _b4(record, source, model)
        if source.name in ("terminal.json", "result.json") and (source.parent / "decision.json").is_file():
            return read_fit(source.parent / "decision.json", model)
        if "terminal" in record or ("decision" in record and "outcome" in record):
            return _campaign(record, source, model)
        raise ValueError("Expected a B4 accepted decision or a completed legacy checkpoint")
    except KeyError as exc:
        raise ValueError(f"Incomplete fit archive {source}: missing {exc.args[0]}") from exc
