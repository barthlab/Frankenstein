from src.data_loader import load_from_xlsx
from src.pipeline import gird_search_pipeline


if __name__ == "__main__":
    filepath = r"C:\Users\maxyc\PycharmProjects\Frankenstein\data\DataFromEunsol\L4 stim fos.xlsx"
    save_path = "./plots/cfos_w_depth"
    ClusteringParams = [
        "Vm",
        "Wc",
        "Rin",
        "depth (um)"  # Optional
    ]
    Evaluations = [
        "Rin",
        "depth (um)",
        "Fos",
        "VC -70 elec stim EPSC",
        "Sex",
        "Age",
        ("Fos", "Vm"),
        ("Fos", "Wc"),
        ("Fos", "Rin"),
        ("Fos", "depth (um)"),
        ("Fos", "VC -70 elec stim EPSC"),
    ]

    dataset = load_from_xlsx(filepath)
    print(dataset)

    gird_search_pipeline(dataset, save_path, ClusteringParams, Evaluations, clustering_anonymize_by="depth (um)", search_only=False)
    