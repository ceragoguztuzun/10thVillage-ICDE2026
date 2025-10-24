import seaborn as sns
import matplotlib.pyplot as plt


def plot_pairwise_heatmap(df, x_col, y_col, value_col="Delta"):
    mean_values = (
        df.groupby([x_col, y_col], observed=True)[value_col]
        .mean()
        .reset_index()
        .pivot(index=y_col, columns=x_col, values=value_col)
    )

    n_x = mean_values.shape[1]
    n_y = mean_values.shape[0]

    # Dynamically scale size with sensible bounds
    width = min(max(n_x * 0.5, 6), 14)
    height = min(max(n_y * 0.6, 4), 10)

    plt.figure(figsize=(width, height))
    sns.heatmap(
        mean_values,
        annot=True,
        fmt=".3f",
        cmap="coolwarm_r",  # red = more harm
        center=0,
        cbar_kws={"label": f"Mean {value_col}"},
        linewidths=0.5,
        annot_kws={"size": 8},
    )
    plt.title(f"Mean {value_col} by {x_col} × {y_col}")
    plt.xlabel(x_col.capitalize())
    plt.ylabel(y_col.capitalize())
    plt.tight_layout()
    plt.show()




