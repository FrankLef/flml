import polars as pl
import numpy as np
import numpy.typing as npt
from typing import Any, Final
from collections.abc import Sequence
import plotly.express as px
import plotly.graph_objects as go
from feature_engine.imputation import MeanMedianImputer
from pyod.models.mcd import MCD
from great_tables import GT

from ..base import Screener

METHOD: Final[str] = "method"
PCT_VAR: Final[str] = "pct"
CUTOFF_VAR: Final[str] = "cutoff"


# Find row outliers using MCD (Mahalanobis).
class MahaScreener(Screener):
    """Find row outliers using MCD (Mahalanobis) for numerical columns.

    Args:
        Screener (_type_): Screener base class.
    """

    def __init__(
        self, name: str, data: pl.DataFrame, cols: Sequence[str], alpha: float
    ) -> None:
        """Process outliers using the Minimum Covariance Determinant.

        Args:
            name (str): Name of data.
            data (pl.DataFrame): Dataframe.
            cols (Sequence[str]): Names of columns to use.
            alpha (float): Alpha, between 0 an 1, usually <= 0.10
        """
        super().__init__(name=name)
        self.data = data
        self.cols = cols
        self.data_sel = data.select(cols)
        self.alpha = alpha
        self.title = f"Mahalnobis (MCD) summary for '{name}'"

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"MahaScreener(name={self.name!r}, data={self.data.shape}, cols={self.cols}, alpha={self.alpha})"
        return msg

    @property
    def elbow_plot(self) -> go.Figure:
        return self.create_elbow_plot()

    @property
    def tabl(self) -> GT:
        tabl = self.create_tabl()
        return tabl

    def execute(self) -> None:
        arr = self.impute_missing()
        self.get_mcd_scores(arr)
        self.elbow_values = self.get_elbow_values()
        self.target_values = self.get_target_values(alpha=self.alpha)
        self._summ = self.create_summary()
        self.data = self.set_outliers(cutoff=self.elbow_values[CUTOFF_VAR])

    def create_summary(self) -> pl.DataFrame:
        elbow_info: dict[str, str | float] = {METHOD: "elbow"}
        elbow_values = self.get_elbow_values()
        elbow_info.update(elbow_values)
        target_info: dict[str, str | float] = {METHOD: "target"}
        target_values = self.get_target_values(alpha=self.alpha)
        target_info.update(target_values)
        summ = pl.DataFrame([elbow_info, target_info])
        return summ

    def impute_missing(self, method: str = "median") -> npt.NDArray[Any]:
        arr = self.data_sel.fill_nan(None).to_numpy()
        mmi = MeanMedianImputer(imputation_method=method)
        mmi.fit(arr)
        transf_arr = mmi.transform(arr)
        return transf_arr

    def get_mcd_scores(self, arr: npt.NDArray[Any], rn: int = 42) -> None:
        clf = MCD(contamination=self.alpha, random_state=rn)
        clf.fit(arr)
        scores = clf.decision_scores_
        sorted_scores = np.sort(scores)
        self.scores = scores
        self.sorted_scores = sorted_scores

    def get_elbow_values(self) -> dict[str, float]:
        # How to tune the contamination score: Find the point on the graph where the curve suddenly spikes upward. The percentage of points after that spike is your ideal contamination rate.

        sorted_scores = self.sorted_scores
        # 2. Get the Mahalanobis distances (decision scores) and sort them
        # PyOD stores the Mahalanobis distance in 'decision_scores_'
        n_points = len(sorted_scores)
        x_indices = np.arange(n_points)

        # 3. Draw a straight line between the first and last points
        # Coordinate of first point: (0, distances[0])
        # Coordinate of last point: (n_points-1, distances[-1])
        p1 = np.array([0, sorted_scores[0]])
        p2 = np.array([n_points - 1, sorted_scores[-1]])

        # 4. Calculate the distance from every point to this straight line
        # Formula for distance from point to line defined by two points (p1, p2)
        line_diff = p2 - p1
        line_len_sq = np.sum(line_diff**2)

        # Vector from p1 to all points on the curve
        points = np.vstack((x_indices, sorted_scores)).T
        vec_to_p1 = points - p1

        # Vector projection to find perpendicular distances
        scalar_proj = np.dot(vec_to_p1, line_diff) / line_len_sq
        projected_points = p1 + np.outer(scalar_proj, line_diff)
        perpendicular_distances = np.sqrt(
            np.sum((points - projected_points) ** 2, axis=1)
        )

        # 5. Find the elbow
        elbow_index = np.argmax(perpendicular_distances)
        elbow_cutoff = sorted_scores[elbow_index]

        elbow_pct: float = len(sorted_scores[sorted_scores > elbow_cutoff]) / n_points
        elbow_values = {CUTOFF_VAR: elbow_cutoff, PCT_VAR: elbow_pct}
        return elbow_values

    def get_target_values(self, alpha: float) -> dict[str, float]:
        sorted_scores = self.sorted_scores
        target_cutoff = np.percentile(sorted_scores, 100 * (1 - alpha))
        target_values = {CUTOFF_VAR: target_cutoff, PCT_VAR: alpha}
        return target_values

    def set_outliers(self, cutoff: float) -> pl.DataFrame:
        scores = self.scores
        data = self.data
        data = data.with_columns(pl.lit(scores).alias("maha_score"))
        data = data.with_columns(pl.col("maha_score").gt(cutoff).alias("maha_outl"))
        return data

    def create_elbow_plot(self) -> go.Figure:
        elbow_cutoff = self.elbow_values[CUTOFF_VAR]
        elbow_pct = self.elbow_values[PCT_VAR]
        target_cutoff = self.target_values[CUTOFF_VAR]
        alpha = self.alpha
        title = f"Sorted Mahalanobis Distances (Squared) for '{self.name}'<br>{elbow_pct=:.1%}, {elbow_cutoff=:.1f}, {alpha=:.1%}, {target_cutoff=:.1f}"

        fig = px.scatter(y=self.sorted_scores, title=title)
        fig.update_layout(xaxis_title=None, yaxis_title="Squared Distance")
        fig.update_layout(template="none")
        fig.add_hline(
            y=elbow_cutoff,
            line_dash="dash",
            line_color="red",
            line_width=2,
            annotation_text=" Elbow Cutoff",
            annotation_position="top left",
        )
        fig.add_hline(
            y=target_cutoff,
            line_dash="dot",
            line_color="purple",
            line_width=2,
            annotation_text=" Target Cutoff",
            annotation_position="top left",
        )
        return fig

    def create_tabl(self) -> GT:
        summ = self._summ
        subtitle = f"date shape {self.data.shape}"
        tabl = (
            GT(summ)
            .tab_header(title=self.title, subtitle=subtitle)
            .tab_stub(rowname_col=METHOD)
            .fmt_percent(columns=PCT_VAR, decimals=1)
            .fmt_number(columns=CUTOFF_VAR, decimals=1)
            # .tab_spanner(label="Statistics", columns=stats_cols)
            # .tab_footnote(
            #     footnote=f"Out Of Tolerance: cv <= {self.nzv_tol}",
            #     locations=loc.column_labels(columns=OOT),
            # )
            # .sub_values(columns=OOT, values=False, replacement="-")
            # .tab_style(
            #     style=style.fill(color=fill_color),
            #     locations=loc.body(columns=CV, rows=pl.col(CV).le(self.nzv_tol)),
            # )
            # .tab_style(
            #     style=style.fill(color=fill_color),
            #     locations=loc.body(columns=OOT, rows=pl.col(OOT).eq(True)),
            # )
            # .tab_style(
            #     style=style.borders(sides=["left"], weight="2px", color="lightgray"),
            #     locations=loc.body(columns="Q1_Sales"),
            # )
            .opt_stylize(style=3, color="pink")
        )

        return tabl
