from ucimlrepo import fetch_ucirepo
import pandas as pd

def load_dataset():
    dataset = fetch_ucirepo(id=560)

    df = pd.concat(
        [dataset.data.features , dataset.data.targets],
        axis=1
    )

    df.rename(columns={"Rented Bike Count" : "Target"} , inplace = True)

    return df