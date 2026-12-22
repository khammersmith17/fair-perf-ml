from enum import Enum
from typing import NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict


class MetricDrift(TypedDict):
    """A single metric that drifted beyond the threshold, and by how much."""

    metric: str
    drift: float


class DriftReport(TypedDict):
    """
    Result of a runtime check. `failed_report` is only present when the check
    did not pass, listing each metric that drifted beyond the threshold.
    """

    passed: bool
    failed_report: NotRequired[list[MetricDrift]]


type PerformanceSnapshot = dict[str, float]
type DriftSnapshot = dict[str, float]


class ModelType(str, Enum):
    LinearRegression = "LinearRegression"
    LogisticRegression = "LogisticRegression"
    BinaryClassification = "BinaryClassification"


class DataBiasMetric(str, Enum):
    ClassImbalance = "ClassImbalance"
    DifferenceInProportionOfLabels = "DifferenceInProportionOfLabels"
    KlDivergence = "KlDivergence"
    JsDivergence = "JsDivergence"
    LpNorm = "LpNorm"
    TotalVariationDistance = "TotalVariationDistance"
    KolmogorovSmirnov = "KolmogorovSmirnov"


class ModelBiasMetric(str, Enum):
    DifferenceInPositivePredictedLabels = "DifferenceInPositivePredictedLabels"
    DisparateImpact = "DisparateImpact"
    AccuracyDifference = "AccuracyDifference"
    RecallDifference = "RecallDifference"
    DifferenceInConditionalAcceptance = "DifferenceInConditionalAcceptance"
    DifferenceInAcceptanceRate = "DifferenceInAcceptanceRate"
    SpecialityDifference = "SpecialityDifference"
    DifferenceInConditionalRejection = "DifferenceInConditionalRejection"
    DifferenceInRejectionRate = "DifferenceInRejectionRate"
    TreatmentEquity = "TreatmentEquity"
    ConditionalDemographicDesparityPredictedLabels = (
        "ConditionalDemographicDesparityPredictedLabels"
    )
    GeneralizedEntropy = "GeneralizedEntropy"


class ClassificationEvaluationMetric(str, Enum):
    BalancedAccuracy = "BalancedAccuracy"
    PrecisionPositive = "PrecisionPositive"
    PrecisionNegative = "PrecisionNegative"
    RecallPositive = "RecallPositive"
    RecallNegative = "RecallNegative"
    Accuracy = "Accuracy"
    F1Score = "F1Score"
    LogLoss = "LogLoss"


class LinearRegressionEvaluationMetric(str, Enum):
    RootMeanSquaredError = "RootMeanSquaredError"
    MeanSquaredError = "MeanSquaredError"
    MeanAbsoluteError = "MeanAbsoluteError"
    RSquared = "RSquared"
    MaxError = "MaxError"
    MeanSquaredLogError = "MeanSquaredLogError"
    RootMeanSquaredLogError = "RootMeanSquaredLogError"
    MeanAbsolutePercentageError = "MeanAbsolutePercentageError"


type ModelPerformanceMetric = (
    LinearRegressionEvaluationMetric | ClassificationEvaluationMetric
)


class ModelBiasBaseline(BaseModel):
    """data model for consistently formatted returns to users"""

    model_config = ConfigDict(extra="forbid", strict=True)
    DifferenceInPositivePredictedLabels: float
    DisparateImpact: float
    AccuracyDifference: float
    RecallDifference: float
    DifferenceInConditionalAcceptance: float
    DifferenceInAcceptanceRate: float
    SpecialityDifference: float
    DifferenceInConditionalRejection: float
    DifferenceInRejectionRate: float
    TreatmentEquity: float
    ConditionalDemographicDesparityPredictedLabels: float
    GeneralizedEntropy: float


class DataBiasBaseline(BaseModel):
    """data model for consistently formatted returns to users"""

    model_config = ConfigDict(extra="forbid", strict=True)
    ClassImbalance: float
    DifferenceInProportionOfLabels: float
    KlDivergence: float
    JsDivergence: float
    LpNorm: float
    TotalVarationDistance: float
    KolmogorovSmirnov: float


# some models for conistent formatting on metric objects
class LinearRegressionReport(BaseModel):
    RootMeanSquaredError: float
    MeanSquaredError: float
    MeanAbsoluteError: float
    RSquared: float
    MaxError: float
    MeanSquaredLogError: float
    RootMeanSquaredLogError: float
    MeanAbsolutePercentageError: float


class LogisticRegressionReport(BaseModel):
    BalancedAccuracy: float
    PrecisionPositive: float
    PrecisionNegative: float
    RecallPositive: float
    RecallNegative: float
    Accuracy: float
    F1Score: float
    LogLoss: float


class BinaryClassificationReport(BaseModel):
    BalancedAccuracy: float
    PrecisionPositive: float
    PrecisionNegative: float
    RecallPositive: float
    RecallNegative: float
    Accuracy: float
    F1Score: float


class ModelPerformanceReport(BaseModel):
    model_type: ModelType
    performance_data: (
        LinearRegressionReport | LogisticRegressionReport | BinaryClassificationReport
    )

    model_config = ConfigDict(extra="forbid")

    def model_dump(self, **kwargs) -> dict:
        kwargs.setdefault("mode", "json")
        return super().model_dump(**kwargs)


# Drift baseline exports and runtime snapshots. Bin values are proportions; raw counts can be
# recovered by multiplying through by `total_samples`.
class ContinuousBaselineExport(BaseModel):
    """Continuous baseline distribution, with the bin edges needed to interpret it."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)
    bin_edges: NDArray[np.float64]
    bins: NDArray[np.float64]


class CategoricalBaselineExport(BaseModel):
    """Categorical baseline distribution, mapping each baseline label to its share."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    bins: dict[str, float]


class ContinuousRuntimeSnapshot(BaseModel):
    """Point-in-time snapshot of a continuous runtime stream against its baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)
    bin_edges: NDArray[np.float64]
    baseline_bins: NDArray[np.float64]
    stream_bins: NDArray[np.float64]
    total_samples: float


class CategoricalRuntimeSnapshot(BaseModel):
    """
    Point-in-time snapshot of a categorical runtime stream against its baseline.
    `unseen` is the share of stream samples with labels absent from the baseline.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    bins: dict[str, float]
    unseen: float
    total_samples: float


type DataBiasDriftMetric = DataBiasMetric | str
type ModelBiasDriftMetric = ModelBiasMetric | str
type ClassificationDriftMetric = ClassificationEvaluationMetric | str
type LinearRegressionDriftMetric = LinearRegressionEvaluationMetric | str
type ModelPerformanceDriftMetric = ModelPerformanceMetric | str

type AnalysisReport = dict[str, float]


type MachineLearningMetric = (
    ModelBiasMetric | DataBiasMetric | ModelPerformanceDriftMetric
)
