import pertpy.data
import scanpy as sc


def load_data(name: str) -> sc.AnnData:
    match name:
        case "kang2018":
            adata = pertpy.data.kang_2018()
            adata.var_names_make_unique()

            return adata
        case _:
            raise ValueError("Dataset not supported.")
