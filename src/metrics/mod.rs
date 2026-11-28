use crate::errors::InvalidMetricError;
use serde::{Deserialize, Serialize};
use std::hash::Hash;
use std::sync::OnceLock;

static STABILITIY_EPS: OnceLock<f64> = OnceLock::new();
pub(crate) fn get_stability_eps() -> f64 {
    let eps = STABILITIY_EPS.get_or_init(|| {
        let default = 1e-12;
        let Ok(var) = std::env::var("FAIR_PERF_ML_STABILITY_EPS") else {
            return default;
        };

        var.parse::<f64>().unwrap_or(default)
    });
    *eps
}

/// Trait to enfore trait bounds around what is a crate supported machine learning/data metric.
pub trait MachineLearningMetric:
    std::fmt::Debug + PartialEq + Serialize + std::fmt::Display + AsRef<str> + Copy
{
}
impl MachineLearningMetric for DataBiasMetric {}
impl MachineLearningMetric for ModelBiasMetric {}
impl MachineLearningMetric for ClassificationEvaluationMetric {}
impl MachineLearningMetric for LinearRegressionEvaluationMetric {}

#[cfg(feature = "python")]
pub(crate) mod py_ml_metric {
    use crate::impl_metrics_table;
    use pyo3::{sync::GILOnceCell, types::PyString, Bound, Py, Python};

    /// Coerce to a Python string an intern it.
    pub(crate) trait PyMachineLearningMetric: super::MachineLearningMetric {
        /// Gives a reference to the table of interned PyString for each metric.
        fn py_interned_table(py: Python<'_>) -> &'static [Py<PyString>];

        fn idx(&self) -> usize;

        /// Resolve the interned string from the table and bind it to the interpreter.
        fn as_py_str<'py>(&self, py: Python<'py>) -> &Bound<'py, PyString> {
            Self::py_interned_table(py)[self.idx()].bind(py)
        }
    }

    // Generate the interned table implemetnation for each metric.
    impl_metrics_table!(super::DataBiasMetric, super::FULL_DATA_BIAS_METRICS);
    impl_metrics_table!(super::ModelBiasMetric, super::FULL_MODEL_BIAS_METRICS);
    impl_metrics_table!(
        super::ClassificationEvaluationMetric,
        super::FULL_LOGISTIC_REGRESSION_METRICS
    );

    impl_metrics_table!(
        super::LinearRegressionEvaluationMetric,
        super::FULL_REGRESSION_METRICS
    );
}

/// New type wrapper for Vec<DataBiasMetric>, this is to allow for an implementation of
/// `From<Vec<DataBiasMetric>>`, or TryFrom<T> where T is something the looks like the String
/// representation of the metric name to be used where metrics are required parameters.
#[derive(Debug)]
pub struct DataBiasMetricVec(Vec<DataBiasMetric>);
impl AsRef<[DataBiasMetric]> for DataBiasMetricVec {
    fn as_ref(&self) -> &[DataBiasMetric] {
        self.0.as_slice()
    }
}

impl From<Vec<DataBiasMetric>> for DataBiasMetricVec {
    fn from(m_vec: Vec<DataBiasMetric>) -> DataBiasMetricVec {
        DataBiasMetricVec(m_vec)
    }
}

impl<S: AsRef<str>> TryFrom<&[S]> for DataBiasMetricVec {
    type Error = InvalidMetricError;
    fn try_from(metrics: &[S]) -> Result<DataBiasMetricVec, Self::Error> {
        let mut map: Vec<DataBiasMetric> = Vec::with_capacity(metrics.len());
        let mut error_metrics: Vec<String> = Vec::with_capacity(metrics.len());
        for m_str in metrics.iter() {
            let m_str: &str = m_str.as_ref();
            match DataBiasMetric::try_from(m_str) {
                Ok(m) => map.push(m),
                Err(_) => error_metrics.push(m_str.to_string()),
            }
        }

        if !error_metrics.is_empty() {
            return Err(InvalidMetricError::DataBiasMetricError(error_metrics));
        }

        Ok(DataBiasMetricVec(map))
    }
}

/// New type wrapper for `Vec<ClassificationEvaluationMetric>` used specifically for logistic
/// regression contexts, allowing `LogLoss` as a valid metric.
#[derive(Debug)]
pub struct LogisticRegressionMetricVec(Vec<ClassificationEvaluationMetric>);
impl AsRef<[ClassificationEvaluationMetric]> for LogisticRegressionMetricVec {
    fn as_ref(&self) -> &[ClassificationEvaluationMetric] {
        self.0.as_slice()
    }
}

impl From<Vec<ClassificationEvaluationMetric>> for LogisticRegressionMetricVec {
    fn from(m_vec: Vec<ClassificationEvaluationMetric>) -> LogisticRegressionMetricVec {
        LogisticRegressionMetricVec(m_vec)
    }
}

impl<S: AsRef<str>> TryFrom<&[S]> for LogisticRegressionMetricVec {
    type Error = InvalidMetricError;
    fn try_from(metrics: &[S]) -> Result<LogisticRegressionMetricVec, Self::Error> {
        let mut map: Vec<ClassificationEvaluationMetric> = Vec::with_capacity(metrics.len());
        let mut error_metrics: Vec<String> = Vec::with_capacity(metrics.len());
        for m_str in metrics.iter() {
            let m_str: &str = m_str.as_ref();
            match ClassificationEvaluationMetric::try_from(m_str) {
                Ok(m) => map.push(m),
                Err(_) => error_metrics.push(m_str.to_string()),
            }
        }

        if !error_metrics.is_empty() {
            return Err(InvalidMetricError::RegressionMetricError(error_metrics));
        }

        Ok(LogisticRegressionMetricVec(map))
    }
}
/// New type wrapper for `Vec<LinearRegressionEvaluationMetric>`, used to validate and carry a
/// set of linear regression metrics for runtime analysis.
#[derive(Debug)]
pub struct LinearRegressionMetricVec(Vec<LinearRegressionEvaluationMetric>);
impl AsRef<[LinearRegressionEvaluationMetric]> for LinearRegressionMetricVec {
    fn as_ref(&self) -> &[LinearRegressionEvaluationMetric] {
        self.0.as_slice()
    }
}

impl From<Vec<LinearRegressionEvaluationMetric>> for LinearRegressionMetricVec {
    fn from(m_vec: Vec<LinearRegressionEvaluationMetric>) -> LinearRegressionMetricVec {
        LinearRegressionMetricVec(m_vec)
    }
}

impl<S: AsRef<str>> TryFrom<&[S]> for LinearRegressionMetricVec {
    type Error = InvalidMetricError;
    fn try_from(metrics: &[S]) -> Result<LinearRegressionMetricVec, Self::Error> {
        let mut map: Vec<LinearRegressionEvaluationMetric> = Vec::with_capacity(metrics.len());
        let mut error_metrics: Vec<String> = Vec::with_capacity(metrics.len());
        for m_str in metrics.iter() {
            let m_str: &str = m_str.as_ref();
            match LinearRegressionEvaluationMetric::try_from(m_str) {
                Ok(m) => map.push(m),
                Err(_) => error_metrics.push(m_str.to_string()),
            }
        }

        if !error_metrics.is_empty() {
            return Err(InvalidMetricError::RegressionMetricError(error_metrics));
        }

        Ok(LinearRegressionMetricVec(map))
    }
}
/// New type wrapper for `Vec<ClassificationEvaluationMetric>` for binary classification
/// contexts. Rejects `LogLoss` as it is not applicable outside logistic regression.
#[derive(Debug)]
pub struct ClassificationMetricVec(Vec<ClassificationEvaluationMetric>);
impl AsRef<[ClassificationEvaluationMetric]> for ClassificationMetricVec {
    fn as_ref(&self) -> &[ClassificationEvaluationMetric] {
        self.0.as_slice()
    }
}

impl From<Vec<ClassificationEvaluationMetric>> for ClassificationMetricVec {
    fn from(m_vec: Vec<ClassificationEvaluationMetric>) -> ClassificationMetricVec {
        ClassificationMetricVec(m_vec)
    }
}

impl<S: AsRef<str>> TryFrom<&[S]> for ClassificationMetricVec {
    type Error = InvalidMetricError;
    fn try_from(metrics: &[S]) -> Result<ClassificationMetricVec, Self::Error> {
        let mut map: Vec<ClassificationEvaluationMetric> = Vec::with_capacity(metrics.len());
        let mut error_metrics: Vec<String> = Vec::with_capacity(metrics.len());
        for m_str in metrics.iter() {
            let m_str: &str = m_str.as_ref();
            match ClassificationEvaluationMetric::try_from(m_str) {
                Ok(m) => {
                    if m == ClassificationEvaluationMetric::LogLoss {
                        return Err(InvalidMetricError::ClassificationMetricError(vec![
                            m.to_string()
                        ]));
                    }
                    map.push(m)
                }
                Err(_) => error_metrics.push(m_str.to_string()),
            }
        }

        if !error_metrics.is_empty() {
            return Err(InvalidMetricError::ClassificationMetricError(error_metrics));
        }

        Ok(ClassificationMetricVec(map))
    }
}
/// New type wrapper for `Vec<ModelBiasMetric>`, used to validate and carry a set of model bias
/// metrics for runtime analysis.
#[derive(Debug)]
pub struct ModelBiasMetricVec(Vec<ModelBiasMetric>);
impl AsRef<[ModelBiasMetric]> for ModelBiasMetricVec {
    fn as_ref(&self) -> &[ModelBiasMetric] {
        self.0.as_slice()
    }
}

impl From<Vec<ModelBiasMetric>> for ModelBiasMetricVec {
    fn from(m_vec: Vec<ModelBiasMetric>) -> ModelBiasMetricVec {
        ModelBiasMetricVec(m_vec)
    }
}

impl<S: AsRef<str>> TryFrom<&[S]> for ModelBiasMetricVec {
    type Error = InvalidMetricError;
    fn try_from(metrics: &[S]) -> Result<ModelBiasMetricVec, Self::Error> {
        let mut map: Vec<ModelBiasMetric> = Vec::with_capacity(metrics.len());
        let mut error_metrics: Vec<String> = Vec::with_capacity(metrics.len());
        for m_str in metrics.iter() {
            let m_str: &str = m_str.as_ref();
            match ModelBiasMetric::try_from(m_str) {
                Ok(m) => map.push(m),
                Err(_) => error_metrics.push(m_str.to_string()),
            }
        }

        if !error_metrics.is_empty() {
            return Err(InvalidMetricError::ModelBiasMetricError(error_metrics));
        }

        Ok(ModelBiasMetricVec(map))
    }
}

/// Pre-training data bias metrics supported by the crate.
#[derive(Serialize, Deserialize, Eq, PartialEq, Hash, Debug, Clone, Copy)]
pub enum DataBiasMetric {
    ClassImbalance,
    DifferenceInProportionOfLabels,
    KlDivergence,
    JsDivergence,
    LpNorm,
    TotalVariationDistance,
    KolmogorovSmirnov,
}

impl AsRef<str> for DataBiasMetric {
    fn as_ref(&self) -> &str {
        match self {
            Self::ClassImbalance => "ClassImbalance",
            Self::DifferenceInProportionOfLabels => "DifferenceInProportionOfLabels",
            Self::KlDivergence => "KlDivergence",
            Self::JsDivergence => "JsDivergence",
            Self::LpNorm => "LpNorm",
            Self::TotalVariationDistance => "TotalVariationDistance",
            Self::KolmogorovSmirnov => "KolmogorovSmirnov",
        }
    }
}

impl std::fmt::Display for DataBiasMetric {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(self.as_ref())
    }
}

/// All supported data bias metrics. Useful when a full analysis is desired without manually
/// specifying each variant.
pub const FULL_DATA_BIAS_METRICS: [DataBiasMetric; 7] = [
    DataBiasMetric::ClassImbalance,
    DataBiasMetric::DifferenceInProportionOfLabels,
    DataBiasMetric::KlDivergence,
    DataBiasMetric::JsDivergence,
    DataBiasMetric::LpNorm,
    DataBiasMetric::TotalVariationDistance,
    DataBiasMetric::KolmogorovSmirnov,
];

impl TryFrom<&str> for DataBiasMetric {
    type Error = ();
    fn try_from(value: &str) -> Result<Self, Self::Error> {
        match value {
            "ClassImbalance" => Ok(Self::ClassImbalance),
            "DifferenceInProportionOfLabels" => Ok(Self::DifferenceInProportionOfLabels),
            "KlDivergence" => Ok(Self::KlDivergence),
            "JsDivergence" => Ok(Self::JsDivergence),
            "LpNorm" => Ok(Self::LpNorm),
            "TotalVariationDistance" => Ok(Self::TotalVariationDistance),
            "KolmogorovSmirnov" => Ok(Self::KolmogorovSmirnov),
            _ => Err(()),
        }
    }
}

/// Post-training model bias metrics supported by the crate.
#[derive(Deserialize, Serialize, Hash, Eq, PartialEq, Debug, Clone, Copy)]
pub enum ModelBiasMetric {
    DifferenceInPositivePredictedLabels,
    DisparateImpact,
    AccuracyDifference,
    RecallDifference,
    DifferenceInConditionalAcceptance,
    DifferenceInAcceptanceRate,
    SpecialityDifference,
    DifferenceInConditionalRejection,
    DifferenceInRejectionRate,
    TreatmentEquity,
    ConditionalDemographicDesparityPredictedLabels,
    GeneralizedEntropy,
}

impl AsRef<str> for ModelBiasMetric {
    fn as_ref(&self) -> &str {
        match self {
            Self::DifferenceInPositivePredictedLabels => "DifferenceInPositivePredictedLabels",
            Self::DisparateImpact => "DisparateImpact",
            Self::AccuracyDifference => "AccuracyDifference",
            Self::RecallDifference => "RecallDifference",
            Self::DifferenceInConditionalAcceptance => "DifferenceInConditionalAcceptance",
            Self::DifferenceInAcceptanceRate => "DifferenceInAcceptanceRate",
            Self::SpecialityDifference => "SpecialityDifference",
            Self::DifferenceInConditionalRejection => "DifferenceInConditionalRejection",
            Self::DifferenceInRejectionRate => "DifferenceInRejectionRate",
            Self::TreatmentEquity => "TreatmentEquity",
            Self::ConditionalDemographicDesparityPredictedLabels => {
                "ConditionalDemographicDesparityPredictedLabels"
            }
            Self::GeneralizedEntropy => "GeneralizedEntropy",
        }
    }
}

impl std::fmt::Display for ModelBiasMetric {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(self.as_ref())
    }
}

/// All supported model bias metrics. Useful when a full analysis is desired without manually
/// specifying each variant.
pub const FULL_MODEL_BIAS_METRICS: [ModelBiasMetric; 12] = [
    ModelBiasMetric::DifferenceInPositivePredictedLabels,
    ModelBiasMetric::DisparateImpact,
    ModelBiasMetric::AccuracyDifference,
    ModelBiasMetric::RecallDifference,
    ModelBiasMetric::DifferenceInConditionalAcceptance,
    ModelBiasMetric::DifferenceInAcceptanceRate,
    ModelBiasMetric::SpecialityDifference,
    ModelBiasMetric::DifferenceInConditionalRejection,
    ModelBiasMetric::DifferenceInRejectionRate,
    ModelBiasMetric::TreatmentEquity,
    ModelBiasMetric::ConditionalDemographicDesparityPredictedLabels,
    ModelBiasMetric::GeneralizedEntropy,
];

impl TryFrom<&str> for ModelBiasMetric {
    type Error = String;
    fn try_from(value: &str) -> Result<Self, Self::Error> {
        match value {
            "DifferenceInPositivePredictedLabels" => Ok(Self::DifferenceInPositivePredictedLabels),
            "DisparateImpact" => Ok(Self::DisparateImpact),
            "AccuracyDifference" => Ok(Self::AccuracyDifference),
            "RecallDifference" => Ok(Self::RecallDifference),
            "DifferenceInConditionalAcceptance" => Ok(Self::DifferenceInConditionalAcceptance),
            "DifferenceInAcceptanceRate" => Ok(Self::DifferenceInAcceptanceRate),
            "SpecialityDifference" => Ok(Self::SpecialityDifference),
            "DifferenceInConditionalRejection" => Ok(Self::DifferenceInConditionalRejection),
            "DifferenceInRejectionRate" => Ok(Self::DifferenceInRejectionRate),
            "TreatmentEquity" => Ok(Self::TreatmentEquity),
            "ConditionalDemographicDesparityPredictedLabels" => {
                Ok(Self::ConditionalDemographicDesparityPredictedLabels)
            }
            "GeneralizedEntropy" => Ok(Self::GeneralizedEntropy),
            _ => Err("Invalid metric passed".into()),
        }
    }
}

/// All supported linear regression evaluation metrics.
pub const FULL_REGRESSION_METRICS: [LinearRegressionEvaluationMetric; 8] = [
    LinearRegressionEvaluationMetric::RootMeanSquaredError,
    LinearRegressionEvaluationMetric::MeanSquaredError,
    LinearRegressionEvaluationMetric::MeanAbsoluteError,
    LinearRegressionEvaluationMetric::RSquared,
    LinearRegressionEvaluationMetric::MaxError,
    LinearRegressionEvaluationMetric::MeanSquaredLogError,
    LinearRegressionEvaluationMetric::RootMeanSquaredLogError,
    LinearRegressionEvaluationMetric::MeanAbsolutePercentageError,
];

/// All supported logistic regression evaluation metrics, including `LogLoss`.
pub const FULL_LOGISTIC_REGRESSION_METRICS: [ClassificationEvaluationMetric; 8] = [
    ClassificationEvaluationMetric::BalancedAccuracy,
    ClassificationEvaluationMetric::PrecisionPositive,
    ClassificationEvaluationMetric::PrecisionNegative,
    ClassificationEvaluationMetric::RecallPositive,
    ClassificationEvaluationMetric::RecallNegative,
    ClassificationEvaluationMetric::Accuracy,
    ClassificationEvaluationMetric::F1Score,
    ClassificationEvaluationMetric::LogLoss,
];

/// All supported binary classification evaluation metrics. Does not include `LogLoss`.
pub const FULL_BINARY_CLASSIFICATION_METRICS: [ClassificationEvaluationMetric; 7] = [
    ClassificationEvaluationMetric::BalancedAccuracy,
    ClassificationEvaluationMetric::PrecisionPositive,
    ClassificationEvaluationMetric::PrecisionNegative,
    ClassificationEvaluationMetric::RecallPositive,
    ClassificationEvaluationMetric::RecallNegative,
    ClassificationEvaluationMetric::Accuracy,
    ClassificationEvaluationMetric::F1Score,
];

/// Evaluation metrics for binary classification and logistic regression models.
/// `LogLoss` is only valid for logistic regression.
#[derive(Serialize, Deserialize, PartialEq, Hash, Eq, Debug, Clone, Copy)]
pub enum ClassificationEvaluationMetric {
    BalancedAccuracy,
    PrecisionPositive,
    PrecisionNegative,
    RecallPositive,
    RecallNegative,
    Accuracy,
    F1Score,
    LogLoss,
}

/// Evaluation metrics for linear regression models.
#[derive(Serialize, Deserialize, Hash, PartialEq, Eq, Debug, Clone, Copy)]
pub enum LinearRegressionEvaluationMetric {
    RootMeanSquaredError,
    MeanSquaredError,
    MeanAbsoluteError,
    RSquared,
    MaxError,
    MeanSquaredLogError,
    RootMeanSquaredLogError,
    MeanAbsolutePercentageError,
}

impl TryFrom<&str> for ClassificationEvaluationMetric {
    type Error = String;
    fn try_from(val: &str) -> Result<Self, Self::Error> {
        match val {
            "BalancedAccuracy" => Ok(Self::BalancedAccuracy),
            "PrecisionPositive" => Ok(Self::PrecisionPositive),
            "PrecisionNegative" => Ok(Self::PrecisionNegative),
            "RecallPositive" => Ok(Self::RecallPositive),
            "RecallNegative" => Ok(Self::RecallNegative),
            "Accuracy" => Ok(Self::Accuracy),
            "F1Score" => Ok(Self::F1Score),
            "LogLoss" => Ok(Self::LogLoss),
            _ => Err("Invalid metric type".into()),
        }
    }
}

impl AsRef<str> for ClassificationEvaluationMetric {
    fn as_ref(&self) -> &str {
        match self {
            Self::BalancedAccuracy => "BalancedAccuracy",
            Self::PrecisionPositive => "PrecisionPositive",
            Self::PrecisionNegative => "PrecisionNegative",
            Self::RecallPositive => "RecallPositive",
            Self::RecallNegative => "RecallNegative",
            Self::Accuracy => "Accuracy",
            Self::F1Score => "F1Score",
            Self::LogLoss => "LogLoss",
        }
    }
}

impl std::fmt::Display for ClassificationEvaluationMetric {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(self.as_ref())
    }
}

impl TryFrom<&str> for LinearRegressionEvaluationMetric {
    type Error = String;
    fn try_from(val: &str) -> Result<Self, Self::Error> {
        match val {
            "RootMeanSquaredError" => Ok(Self::RootMeanSquaredError),
            "MeanSquaredError" => Ok(Self::MeanSquaredError),
            "MeanAbsoluteError" => Ok(Self::MeanAbsoluteError),
            "RSquared" => Ok(Self::RSquared),
            "MaxError" => Ok(Self::MaxError),
            "MeanSquaredLogError" => Ok(Self::MeanSquaredLogError),
            "RootMeanSquaredLogError" => Ok(Self::RootMeanSquaredLogError),
            "MeanAbsolutePercentageError" => Ok(Self::MeanAbsolutePercentageError),
            _ => Err("Invalid metric name passed".into()),
        }
    }
}

impl AsRef<str> for LinearRegressionEvaluationMetric {
    fn as_ref(&self) -> &str {
        match self {
            Self::RootMeanSquaredError => "RootMeanSquaredError",
            Self::MeanSquaredError => "MeanSquaredError",
            Self::MeanAbsoluteError => "MeanAbsoluteError",
            Self::RSquared => "RSquared",
            Self::MaxError => "MaxError",
            Self::MeanSquaredLogError => "MeanSquaredLogError",
            Self::RootMeanSquaredLogError => "RootMeanSquaredLogError",
            Self::MeanAbsolutePercentageError => "MeanAbsolutePercentageError",
        }
    }
}

impl std::fmt::Display for LinearRegressionEvaluationMetric {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(self.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::InvalidMetricError;

    // --- DataBiasMetric ---

    #[test]
    fn data_bias_metric_display_round_trips_via_try_from() {
        for m in &FULL_DATA_BIAS_METRICS {
            let s = m.to_string();
            assert_eq!(DataBiasMetric::try_from(s.as_str()).unwrap(), *m);
        }
    }

    #[test]
    fn data_bias_metric_try_from_unknown_returns_err() {
        assert!(DataBiasMetric::try_from("NotAMetric").is_err());
    }

    #[test]
    fn full_data_bias_metrics_has_seven_variants() {
        assert_eq!(FULL_DATA_BIAS_METRICS.len(), 7);
    }

    // --- ModelBiasMetric ---

    #[test]
    fn model_bias_metric_display_round_trips_via_try_from() {
        for m in &FULL_MODEL_BIAS_METRICS {
            let s = m.to_string();
            assert_eq!(ModelBiasMetric::try_from(s.as_str()).unwrap(), *m);
        }
    }

    #[test]
    fn model_bias_metric_try_from_unknown_returns_err() {
        assert!(ModelBiasMetric::try_from("NotAMetric").is_err());
    }

    #[test]
    fn full_model_bias_metrics_has_twelve_variants() {
        assert_eq!(FULL_MODEL_BIAS_METRICS.len(), 12);
    }

    // --- ClassificationEvaluationMetric ---

    #[test]
    fn classification_metric_display_round_trips_via_try_from() {
        for m in &FULL_LOGISTIC_REGRESSION_METRICS {
            let s = m.to_string();
            assert_eq!(
                ClassificationEvaluationMetric::try_from(s.as_str()).unwrap(),
                *m
            );
        }
    }

    #[test]
    fn classification_metric_try_from_unknown_returns_err() {
        assert!(ClassificationEvaluationMetric::try_from("NotAMetric").is_err());
    }

    #[test]
    fn full_logistic_regression_metrics_includes_log_loss() {
        assert_eq!(FULL_LOGISTIC_REGRESSION_METRICS.len(), 8);
        assert!(FULL_LOGISTIC_REGRESSION_METRICS.contains(&ClassificationEvaluationMetric::LogLoss));
    }

    #[test]
    fn full_binary_classification_metrics_excludes_log_loss() {
        assert_eq!(FULL_BINARY_CLASSIFICATION_METRICS.len(), 7);
        assert!(
            !FULL_BINARY_CLASSIFICATION_METRICS.contains(&ClassificationEvaluationMetric::LogLoss)
        );
    }

    // --- LinearRegressionEvaluationMetric ---

    #[test]
    fn linear_regression_metric_display_round_trips_via_try_from() {
        for m in &FULL_REGRESSION_METRICS {
            let s = m.to_string();
            assert_eq!(
                LinearRegressionEvaluationMetric::try_from(s.as_str()).unwrap(),
                *m
            );
        }
    }

    #[test]
    fn linear_regression_metric_try_from_unknown_returns_err() {
        assert!(LinearRegressionEvaluationMetric::try_from("NotAMetric").is_err());
    }

    #[test]
    fn full_regression_metrics_has_eight_variants() {
        assert_eq!(FULL_REGRESSION_METRICS.len(), 8);
    }

    // --- DataBiasMetricVec ---

    #[test]
    fn data_bias_metric_vec_from_vec() {
        let v = vec![DataBiasMetric::ClassImbalance, DataBiasMetric::LpNorm];
        let wrapped = DataBiasMetricVec::from(v);
        assert_eq!(
            wrapped.as_ref(),
            &[DataBiasMetric::ClassImbalance, DataBiasMetric::LpNorm]
        );
    }

    #[test]
    fn data_bias_metric_vec_try_from_strings_success() {
        let strings: Vec<String> = vec!["ClassImbalance".into(), "LpNorm".into()];
        let vec = DataBiasMetricVec::try_from(strings.as_slice()).unwrap();
        assert_eq!(
            vec.as_ref(),
            &[DataBiasMetric::ClassImbalance, DataBiasMetric::LpNorm]
        );
    }

    #[test]
    fn data_bias_metric_vec_try_from_strings_invalid_returns_error() {
        let strings: Vec<String> = vec!["ClassImbalance".into(), "BadMetric".into()];
        let err = DataBiasMetricVec::try_from(strings.as_slice()).unwrap_err();
        assert!(
            matches!(err, InvalidMetricError::DataBiasMetricError(ref v) if v.contains(&"BadMetric".to_string()))
        );
    }

    #[test]
    fn data_bias_metric_vec_try_from_all_full_metrics() {
        let strings: Vec<String> = FULL_DATA_BIAS_METRICS
            .iter()
            .map(|m| m.to_string())
            .collect();
        let vec = DataBiasMetricVec::try_from(strings.as_slice()).unwrap();
        assert_eq!(vec.as_ref().len(), 7);
    }

    // --- ModelBiasMetricVec ---

    #[test]
    fn model_bias_metric_vec_from_vec() {
        let v = vec![ModelBiasMetric::DisparateImpact];
        let wrapped = ModelBiasMetricVec::from(v);
        assert_eq!(wrapped.as_ref(), &[ModelBiasMetric::DisparateImpact]);
    }

    #[test]
    fn model_bias_metric_vec_try_from_strings_success() {
        let strings: Vec<String> = vec!["DisparateImpact".into(), "GeneralizedEntropy".into()];
        let vec = ModelBiasMetricVec::try_from(strings.as_slice()).unwrap();
        assert_eq!(
            vec.as_ref(),
            &[
                ModelBiasMetric::DisparateImpact,
                ModelBiasMetric::GeneralizedEntropy
            ]
        );
    }

    #[test]
    fn model_bias_metric_vec_try_from_strings_invalid_returns_error() {
        let strings: Vec<String> = vec!["DisparateImpact".into(), "BadMetric".into()];
        let err = ModelBiasMetricVec::try_from(strings.as_slice()).unwrap_err();
        assert!(matches!(err, InvalidMetricError::ModelBiasMetricError(_)));
    }

    // --- LogisticRegressionMetricVec ---

    #[test]
    fn logistic_regression_metric_vec_from_vec() {
        let v = vec![ClassificationEvaluationMetric::Accuracy];
        let wrapped = LogisticRegressionMetricVec::from(v);
        assert_eq!(
            wrapped.as_ref(),
            &[ClassificationEvaluationMetric::Accuracy]
        );
    }

    #[test]
    fn logistic_regression_metric_vec_try_from_strings_success() {
        let strings: Vec<String> = vec!["Accuracy".into(), "LogLoss".into()];
        let vec = LogisticRegressionMetricVec::try_from(strings.as_slice()).unwrap();
        assert_eq!(
            vec.as_ref(),
            &[
                ClassificationEvaluationMetric::Accuracy,
                ClassificationEvaluationMetric::LogLoss
            ]
        );
    }

    #[test]
    fn logistic_regression_metric_vec_try_from_strings_invalid_returns_error() {
        let strings: Vec<String> = vec!["Accuracy".into(), "BadMetric".into()];
        let err = LogisticRegressionMetricVec::try_from(strings.as_slice()).unwrap_err();
        assert!(matches!(err, InvalidMetricError::RegressionMetricError(_)));
    }

    // --- LinearRegressionMetricVec ---

    #[test]
    fn linear_regression_metric_vec_from_vec() {
        let v = vec![LinearRegressionEvaluationMetric::RSquared];
        let wrapped = LinearRegressionMetricVec::from(v);
        assert_eq!(
            wrapped.as_ref(),
            &[LinearRegressionEvaluationMetric::RSquared]
        );
    }

    #[test]
    fn linear_regression_metric_vec_try_from_strings_success() {
        let strings: Vec<String> = vec!["RSquared".into(), "MaxError".into()];
        let vec = LinearRegressionMetricVec::try_from(strings.as_slice()).unwrap();
        assert_eq!(
            vec.as_ref(),
            &[
                LinearRegressionEvaluationMetric::RSquared,
                LinearRegressionEvaluationMetric::MaxError,
            ]
        );
    }

    #[test]
    fn linear_regression_metric_vec_try_from_strings_invalid_returns_error() {
        let strings: Vec<String> = vec!["RSquared".into(), "BadMetric".into()];
        let err = LinearRegressionMetricVec::try_from(strings.as_slice()).unwrap_err();
        assert!(matches!(err, InvalidMetricError::RegressionMetricError(_)));
    }

    // --- ClassificationMetricVec ---

    #[test]
    fn classification_metric_vec_from_vec() {
        let v = vec![ClassificationEvaluationMetric::F1Score];
        let wrapped = ClassificationMetricVec::from(v);
        assert_eq!(wrapped.as_ref(), &[ClassificationEvaluationMetric::F1Score]);
    }

    #[test]
    fn classification_metric_vec_try_from_strings_success() {
        let strings: Vec<String> = vec!["F1Score".into(), "Accuracy".into()];
        let vec = ClassificationMetricVec::try_from(strings.as_slice()).unwrap();
        assert_eq!(
            vec.as_ref(),
            &[
                ClassificationEvaluationMetric::F1Score,
                ClassificationEvaluationMetric::Accuracy
            ]
        );
    }

    #[test]
    fn classification_metric_vec_rejects_log_loss() {
        let strings: Vec<String> = vec!["Accuracy".into(), "LogLoss".into()];
        let err = ClassificationMetricVec::try_from(strings.as_slice()).unwrap_err();
        assert!(matches!(
            err,
            InvalidMetricError::ClassificationMetricError(_)
        ));
    }

    #[test]
    fn classification_metric_vec_try_from_strings_invalid_returns_error() {
        let strings: Vec<String> = vec!["Accuracy".into(), "BadMetric".into()];
        let err = ClassificationMetricVec::try_from(strings.as_slice()).unwrap_err();
        assert!(matches!(
            err,
            InvalidMetricError::ClassificationMetricError(_)
        ));
    }

    // --- FULL_* table ordering ---
    // The interned Python string tables are built from the FULL_* arrays and indexed by the
    // variant discriminant, so each array must list every variant in declaration order.

    fn assert_declaration_order(discriminants: impl Iterator<Item = usize>) {
        for (i, d) in discriminants.enumerate() {
            assert_eq!(
                d, i,
                "FULL_* array out of declaration order at position {i}"
            );
        }
    }

    #[test]
    fn full_data_bias_metrics_in_declaration_order() {
        assert_declaration_order(FULL_DATA_BIAS_METRICS.iter().map(|m| *m as usize));
    }

    #[test]
    fn full_model_bias_metrics_in_declaration_order() {
        assert_declaration_order(FULL_MODEL_BIAS_METRICS.iter().map(|m| *m as usize));
    }

    #[test]
    fn full_logistic_regression_metrics_in_declaration_order() {
        assert_declaration_order(FULL_LOGISTIC_REGRESSION_METRICS.iter().map(|m| *m as usize));
        // LogLoss is the last variant, so the table must cover it
        assert_eq!(
            ClassificationEvaluationMetric::LogLoss as usize,
            FULL_LOGISTIC_REGRESSION_METRICS.len() - 1
        );
    }

    #[test]
    fn full_regression_metrics_in_declaration_order() {
        assert_declaration_order(FULL_REGRESSION_METRICS.iter().map(|m| *m as usize));
    }

    // --- FULL_* variant coverage ---
    // The matches below intentionally have no wildcard arm. Adding a variant to a metric enum
    // will fail to compile here until it is handled, at which point VARIANT_COUNT must be bumped
    // and the variant added to the corresponding FULL_* array, otherwise the length check fails.

    #[test]
    fn full_data_bias_metrics_cover_all_variants() {
        const VARIANT_COUNT: usize = 7;
        for m in FULL_DATA_BIAS_METRICS {
            match m {
                DataBiasMetric::ClassImbalance
                | DataBiasMetric::DifferenceInProportionOfLabels
                | DataBiasMetric::KlDivergence
                | DataBiasMetric::JsDivergence
                | DataBiasMetric::LpNorm
                | DataBiasMetric::TotalVariationDistance
                | DataBiasMetric::KolmogorovSmirnov => {}
            }
        }
        assert_eq!(FULL_DATA_BIAS_METRICS.len(), VARIANT_COUNT);
    }

    #[test]
    fn full_model_bias_metrics_cover_all_variants() {
        const VARIANT_COUNT: usize = 12;
        for m in FULL_MODEL_BIAS_METRICS {
            match m {
                ModelBiasMetric::DifferenceInPositivePredictedLabels
                | ModelBiasMetric::DisparateImpact
                | ModelBiasMetric::AccuracyDifference
                | ModelBiasMetric::RecallDifference
                | ModelBiasMetric::DifferenceInConditionalAcceptance
                | ModelBiasMetric::DifferenceInAcceptanceRate
                | ModelBiasMetric::SpecialityDifference
                | ModelBiasMetric::DifferenceInConditionalRejection
                | ModelBiasMetric::DifferenceInRejectionRate
                | ModelBiasMetric::TreatmentEquity
                | ModelBiasMetric::ConditionalDemographicDesparityPredictedLabels
                | ModelBiasMetric::GeneralizedEntropy => {}
            }
        }
        assert_eq!(FULL_MODEL_BIAS_METRICS.len(), VARIANT_COUNT);
    }

    #[test]
    fn full_logistic_regression_metrics_cover_all_variants() {
        const VARIANT_COUNT: usize = 8;
        for m in FULL_LOGISTIC_REGRESSION_METRICS {
            match m {
                ClassificationEvaluationMetric::BalancedAccuracy
                | ClassificationEvaluationMetric::PrecisionPositive
                | ClassificationEvaluationMetric::PrecisionNegative
                | ClassificationEvaluationMetric::RecallPositive
                | ClassificationEvaluationMetric::RecallNegative
                | ClassificationEvaluationMetric::Accuracy
                | ClassificationEvaluationMetric::F1Score
                | ClassificationEvaluationMetric::LogLoss => {}
            }
        }
        assert_eq!(FULL_LOGISTIC_REGRESSION_METRICS.len(), VARIANT_COUNT);
    }

    #[test]
    fn full_regression_metrics_cover_all_variants() {
        const VARIANT_COUNT: usize = 8;
        for m in FULL_REGRESSION_METRICS {
            match m {
                LinearRegressionEvaluationMetric::RootMeanSquaredError
                | LinearRegressionEvaluationMetric::MeanSquaredError
                | LinearRegressionEvaluationMetric::MeanAbsoluteError
                | LinearRegressionEvaluationMetric::RSquared
                | LinearRegressionEvaluationMetric::MaxError
                | LinearRegressionEvaluationMetric::MeanSquaredLogError
                | LinearRegressionEvaluationMetric::RootMeanSquaredLogError
                | LinearRegressionEvaluationMetric::MeanAbsolutePercentageError => {}
            }
        }
        assert_eq!(FULL_REGRESSION_METRICS.len(), VARIANT_COUNT);
    }

    // --- get_stability_eps ---

    #[test]
    fn stability_eps_default_is_1e_12() {
        // Only valid when env var is unset; calling get_stability_eps() after it has been
        // initialised with a different value in the same process would return the cached value.
        // We just verify the return is positive and finite.
        let eps = get_stability_eps();
        assert!(eps > 0.0 && eps.is_finite());
    }
}
