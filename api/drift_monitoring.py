import bisect
import math
from collections.abc import Mapping, Sequence


def _bin_counts(values: Sequence[float], boundaries: Sequence[float]) -> list[int]:
    counts = [0] * (len(boundaries) + 1)
    for value in values:
        counts[bisect.bisect_right(boundaries, value)] += 1
    return counts


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def build_feature_reference(values: Sequence[float]) -> dict[str, object]:
    if not values:
        raise ValueError("Une référence de dérive nécessite au moins une valeur.")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Les valeurs de référence doivent être finies.")

    ordered = sorted(float(value) for value in values)
    unique_values = sorted(set(ordered))
    if len(unique_values) == 1:
        margin = max(abs(unique_values[0]) * 0.01, 1e-6)
        boundaries = [
            unique_values[0] - margin,
            unique_values[0] + margin,
        ]
    elif len(unique_values) <= 10:
        boundaries = [
            (left + right) / 2
            for left, right in zip(unique_values, unique_values[1:])
        ]
    else:
        boundaries = sorted(
            {
                _quantile(ordered, probability)
                for probability in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
            }
        )

    counts = _bin_counts(ordered, boundaries)
    percentages = [count / len(ordered) for count in counts]
    return {
        "boundaries": boundaries,
        "percentages": percentages,
        "sample_size": len(ordered),
    }


def population_stability_index(
    reference: Mapping[str, object], values: Sequence[float]
) -> float:
    boundaries = reference.get("boundaries")
    expected = reference.get("percentages")
    if not isinstance(boundaries, list) or not isinstance(expected, list):
        raise ValueError("La référence de dérive est mal formée.")
    if not values:
        raise ValueError("Le calcul du PSI nécessite au moins une valeur.")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Les valeurs observées doivent être finies.")

    counts = _bin_counts(values, boundaries)
    if len(counts) != len(expected):
        raise ValueError("Le nombre de classes de la référence est invalide.")
    observed = [count / len(values) for count in counts]
    epsilon = 1e-6
    return sum(
        (actual - baseline)
        * math.log((actual + epsilon) / (baseline + epsilon))
        for baseline, actual in zip(expected, observed)
    )


def evaluate_feature_drift(
    reference: Mapping[str, Mapping[str, object]],
    observations: Sequence[Mapping[str, float]],
    feature_names: Sequence[str],
    threshold: float = 0.2,
) -> dict[str, object]:
    if not observations:
        raise ValueError("Aucune observation disponible pour évaluer la dérive.")

    feature_results = []
    for name in feature_names:
        if name not in reference:
            raise ValueError(f"Référence absente pour la variable {name}.")
        if any(name not in observation for observation in observations):
            raise ValueError(f"Variable {name} absente d'une observation.")
        values = [observation[name] for observation in observations]
        psi = population_stability_index(reference[name], values)
        feature_results.append(
            {"feature": name, "psi": psi, "drifted": psi >= threshold}
        )

    drifted = [item["feature"] for item in feature_results if item["drifted"]]
    return {
        "sample_size": len(observations),
        "threshold": threshold,
        "drifted_features": drifted,
        "drifted_feature_count": len(drifted),
        "max_psi": max(item["psi"] for item in feature_results),
        "features": feature_results,
    }
