"""
explore.py - Exploration rapide de Forest Covertype
===============================================================
Graphiques sauvegardés dans data/plots/ :
  - class_distribution.png  : part de chaque type de forêt (déséquilibre)
  - elevation_by_class.png  : altitude par classe (la feature la plus forte)
  - correlation_numeric.png : corrélations entre les 10 mesures numériques

Pour cela on va lancer : python src/explore.py   (après prepare.py)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

CLASS_NAMES = {1: "Épicéa/sapin", 2: "Pin tordu", 3: "Pin ponderosa", 4: "Peuplier/saule",
               5: "Tremble", 6: "Douglas", 7: "Krummholz"}
NUMERIC = ["Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
           "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
           "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
           "Horizontal_Distance_To_Fire_Points"]


def main():
    os.makedirs("data/plots", exist_ok=True)
    df = pd.read_csv("data/raw/covtype.csv")
    df["classe"] = df["Cover_Type"].map(lambda c: f"{c} · {CLASS_NAMES[c]}")
    print(f"Shape : {df.shape}")
    print(f"Valeurs manquantes : {int(df.isnull().sum().sum())}")
    print(df[NUMERIC].describe().round(1).T)

    # ----- 1. Déséquilibre des classes ---------
    share = df["classe"].value_counts(normalize=True).sort_index() * 100
    plt.figure(figsize=(9, 4))
    share.plot.barh(color="#2E7D4F").invert_yaxis()
    for i, v in enumerate(share):
        plt.text(v + 0.5, i, f"{v:.1f} %", va="center")
    plt.title("Part de chaque type de forêt (%)")
    plt.tight_layout()
    plt.savefig("data/plots/class_distribution.png", dpi=150)

    # ----- 2. Altitude par classe ----- -----------------------------
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df, x="Elevation", y="classe", order=sorted(df["classe"].unique()),
                color="#9BD3AE", fliersize=1)
    plt.title("Altitude par type de forêt : chaque espèce a son étage")
    plt.tight_layout()
    plt.savefig("data/plots/elevation_by_class.png", dpi=150)

    # ----- 3. Corrélations des mesures numériques ----- -----------------
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[NUMERIC].corr(), annot=True, fmt=".2f", cmap="Greens", vmin=-1, vmax=1)
    plt.title("Corrélations entre les 10 mesures numériques")
    plt.tight_layout()
    plt.savefig("data/plots/correlation_numeric.png", dpi=150)

    plt.close("all")
    print("✓ Graphiques dans data/plots/")


if __name__ == "__main__":
    main()