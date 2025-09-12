
import numpy as np
import pandas as pd
from scipy import stats
from collections import defaultdict
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

from src.data_core import Dataset
from src.utils.variable_type import is_continuous


def quick_anova(values, labels):
    grouped_data = defaultdict(list)
    for label, value in zip(labels, values):
        if not pd.isna(label) and not pd.isna(value):
            grouped_data[label].append(value)
            
    # Return NaN if there are fewer than two groups with data
    if len(grouped_data) < 2:
        return float('nan'), float('nan')

    data_for_anova = list(grouped_data.values())
    f_statistic, p_value = stats.f_oneway(*data_for_anova)
    return f_statistic, p_value

def quick_chi_square(categories, labels):
    crosstable = pd.crosstab(labels, categories)
    chi2, p_value, _, _ = stats.chi2_contingency(crosstable)
    return chi2, p_value

def evaluate_clustering(labeled_dataset: Dataset, postproc_data: pd.DataFrame, postproc_label: np.ndarray, 
                        evaluate_instructions: list[str|tuple[str, str]]):
    clustering_label = labeled_dataset.get_param_list('clustering_label')
    meta_data = {
        "silhouette score (-1~1, higher is better)": silhouette_score(postproc_data, postproc_label),
        "calinski harabasz score (higher is better)": calinski_harabasz_score(postproc_data, postproc_label),
        "davies bouldin score (lower is better)": davies_bouldin_score(postproc_data, postproc_label),
    }
    for instruction in evaluate_instructions:
        if isinstance(instruction, str):
            # apply ANOVA on single variable
            evaluation_variable = labeled_dataset.get_param_list(instruction)
            if is_continuous(evaluation_variable):
                _, p_value = quick_anova(evaluation_variable, clustering_label)
                meta_data[f"anova pvalue {instruction}"] = p_value
            else:
                _, p_value = quick_chi_square(evaluation_variable, clustering_label)
                meta_data[f"chi2 pvalue {instruction}"] = p_value
        elif isinstance(instruction, tuple):
            # apply correlation on pair of variables
            assert len (instruction) == 2
            var1 = labeled_dataset.get_param_list(instruction[0])
            var2 = labeled_dataset.get_param_list(instruction[1])
            if not(is_continuous(var1)) and is_continuous(var2):
                tmp_df = pd.DataFrame({"var1": var1, "var2": var2, "label": clustering_label})
                for name, group in tmp_df.groupby("var1"):
                    _, p_value = quick_anova(group["var2"], group["label"])
                    meta_data[f"anova pvalue {instruction[1]} when {instruction[0]}={name}"] = p_value
            else:
                raise NotImplementedError(f"Not implemented for such instruction case: {instruction}")
        else:
            raise ValueError(f"Invalid evaluate instruction: {instruction}")
    return meta_data
