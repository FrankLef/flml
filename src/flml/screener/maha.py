import polars as pl
import numpy as np
import numpy.typing as npt
from typing import Any
from collections.abc import Sequence
import plotly.express as px
import plotly.graph_objects as go
from feature_engine.imputation import MeanMedianImputer
from pyod.models.mcd import MCD
# from great_tables import GT, loc, style

from .base import Screener


class MahaScreener(Screener):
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
        self.data_sel = data.select(cols)
        self.alpha = alpha

    @property
    def elbow_plot(self) -> go.Figure:
        return self.create_elbow_plot()

    def execute(self) -> None:
        arr = self.impute_missing()
        self.get_mcd_scores(arr)
        self.elbow_values = self.get_elbow_values(self.sorted_scores)
        self.target_values = self.get_target_values(
            self.sorted_scores, alpha=self.alpha
        )
        # How to tune the contaminaiton score: Find the point on the graph where the curve suddenly spikes upward. The percentage of points after that spike is your ideal contamination rate.
        self.data = self.set_outliers(
            scores=self.scores, cutoff=self.elbow_values["cutoff"]
        )

    def create_summary(self):
        pass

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

    def get_elbow_values(self, sorted_scores: npt.NDArray[Any]) -> dict[str, float]:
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
        elbow_values = {"cutoff": elbow_cutoff, "pct": elbow_pct}
        return elbow_values

    def get_target_values(
        self, sorted_scores: npt.NDArray[Any], alpha: float
    ) -> dict[str, float]:
        target_cutoff = np.percentile(sorted_scores, 100 * (1 - alpha))
        target_values = {"cutoff": target_cutoff, "pct": alpha}
        return target_values

    def set_outliers(self, scores: npt.NDArray[Any], cutoff: float) -> pl.DataFrame:
        data = self.data
        data = data.with_columns(pl.lit(scores).alias("maha_score"))
        data = data.with_columns(pl.col("maha_score").gt(cutoff).alias("maha_outl"))
        return data

    def create_elbow_plot(self) -> go.Figure:
        elbow_cutoff = self.elbow_values["cutoff"]
        elbow_pct = self.elbow_values["pct"]
        target_cutoff = self.target_values["cutoff"]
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
